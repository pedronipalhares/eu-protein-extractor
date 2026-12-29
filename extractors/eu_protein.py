import pandas as pd
import requests
import sys
import warnings
import logging
from typing import Dict, Any, List, Tuple
from datetime import datetime
from pathlib import Path
import concurrent.futures
from functools import lru_cache
import time
import numpy as np
from import_utils import save_dataset, ensure_datasets_dir

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Offline compatibility.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402
OFFLINE_ENABLED = True

# Suppress warnings
warnings.filterwarnings("ignore")
warnings.simplefilter(action='ignore', category=FutureWarning)

# ensure_datasets_dir is now imported from import_utils

class EUProteinExtractor:
    def __init__(self):
        # The legacy host www.ec.europa.eu/agrifood/api/ now 301s to the EC API
        # gateway below. The gateway's router does not tolerate a trailing
        # slash on the resource path (it answers 404), so hit it directly and
        # keep every endpoint path slash-free.
        self.root_url = 'https://api.tech.ec.europa.eu/agrifood/api/'
        self.begin_date = '01/01/2024'
        self.end_date = datetime.today().strftime('%d/%m/%Y')
        self.member_state = 'EU'
        
        # Create a session for connection pooling
        self.session = requests.Session()
        
        # Define filenames for each dataset
        self.filenames = {
            'beef_prices': 'EU_PROTEIN_BEEF_PRICES.csv',
            'beef_production': 'EU_PROTEIN_BEEF_PRODUCTION.csv',
            'chicken_prices': 'EU_PROTEIN_CHICKEN_PRICES.csv',
            'chicken_production': 'EU_PROTEIN_CHICKEN_PRODUCTION.csv',
            'egg_prices': 'EU_PROTEIN_EGG_PRICES.csv'
        }
        
        # Define API endpoints and their parameters
        self.endpoints = {
            'beef_prices': ('beef/prices', {
                'beginDate': self.begin_date,
                'endDate': self.end_date,
                'memberStateCodes': self.member_state,
                'productCodes': 'ACZURO'
            }),
            'beef_production': ('beef/production', {
                'beginDate': self.begin_date,
                'endDate': self.end_date
            }),
            'chicken_prices': ('poultry/prices', {
                'beginDate': self.begin_date,
                'endDate': self.end_date,
                'memberStateCodes': self.member_state
            }),
            'chicken_production': ('poultry/production', {
                'beginDate': self.begin_date,
                'endDate': self.end_date
            }),
            'egg_prices': ('poultry/egg/prices', {
                'beginDate': self.begin_date,
                'endDate': self.end_date,
                'memberStateCodes': self.member_state
            })
        }
        
        # Retry policy for the flapping EC API gateway (see _fetch_data).
        # Bad windows can last a minute or two, so the backoff ladder spans
        # roughly two minutes per endpoint -- comfortably inside the workflow
        # timeout even though all five endpoints run concurrently.
        self.max_attempts = 8
        self.retry_backoff = (2, 4, 8, 15, 20, 25, 30)
        self.retry_statuses = frozenset({404, 408, 429, 500, 502, 503, 504})
        self.request_timeout = (15, 180)  # (connect, read); beef/production is ~12 MB
        self.request_headers = {
            'User-Agent': ('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) '
                           'AppleWebKit/537.36 (KHTML, like Gecko) '
                           'Chrome/127.0.0.0 Safari/537.36'),
            'Accept': 'application/json',
        }

        # Outlier detection parameters
        self.outlier_threshold = 3.0  # Z-score threshold for outliers
        self.outlier_countries = ['PL']  # Countries with known outliers (Poland)

    def __del__(self):
        """Clean up resources"""
        if hasattr(self, 'session'):
            self.session.close()
            
    def _filter_outliers(self, df: pd.DataFrame, price_col: str, group_cols: List[str] = None) -> pd.DataFrame:
        """
        Filter outliers based on Z-score, with special attention to Poland data
        
        Args:
            df: DataFrame containing the data
            price_col: Column name containing price data
            group_cols: Columns to group by for outlier detection, if any
            
        Returns:
            DataFrame with outliers filtered out
        """
        if df.empty:
            return df
            
        # Create a copy to avoid modifying the original
        df_filtered = df.copy()
        
        # Filter Poland data specifically (more stringent)
        if 'memberStateCode' in df_filtered.columns:
            poland_mask = df_filtered['memberStateCode'] == 'PL'
            if poland_mask.any():
                # For Poland, use a more stringent approach
                poland_data = df_filtered[poland_mask]
                if not poland_data.empty and len(poland_data) > 1:
                    # Calculate robust statistics for Poland
                    q1 = poland_data[price_col].quantile(0.25)
                    q3 = poland_data[price_col].quantile(0.75)
                    iqr = q3 - q1
                    lower_bound = q1 - 1.5 * iqr
                    upper_bound = q3 + 1.5 * iqr
                    
                    # Identify Poland outliers
                    outliers_poland = (poland_data[price_col] < lower_bound) | (poland_data[price_col] > upper_bound)
                    logger.info(f"Identified {outliers_poland.sum()} outliers in Poland data")
                    
                    # Replace Poland outliers with NaN
                    poland_indices = poland_data.index[outliers_poland]
                    if not poland_indices.empty:
                        df_filtered.loc[poland_indices, price_col] = np.nan
        
        # General outlier detection by groups if specified
        if group_cols:
            for name, group in df_filtered.groupby(group_cols):
                if len(group) > 1:  # Only process groups with more than one data point
                    # Calculate Z-scores
                    z_scores = np.abs((group[price_col] - group[price_col].mean()) / group[price_col].std())
                    outliers = z_scores > self.outlier_threshold
                    
                    # Get indices of outliers
                    outlier_indices = group.index[outliers]
                    if not outlier_indices.empty:
                        logger.info(f"Identified {len(outlier_indices)} outliers in group {name}")
                        df_filtered.loc[outlier_indices, price_col] = np.nan
        else:
            # Process entire dataset if no groups
            if len(df_filtered) > 1:
                z_scores = np.abs((df_filtered[price_col] - df_filtered[price_col].mean()) / df_filtered[price_col].std())
                outliers = z_scores > self.outlier_threshold
                
                # Get indices of outliers
                outlier_indices = df_filtered.index[outliers]
                if not outlier_indices.empty:
                    logger.info(f"Identified {len(outlier_indices)} outliers in the dataset")
                    df_filtered.loc[outlier_indices, price_col] = np.nan
        
        # Drop rows with NaN prices if needed
        # df_filtered = df_filtered.dropna(subset=[price_col])
                    
        return df_filtered

    @lru_cache(maxsize=32)
    def _fetch_data(self, endpoint: str, params_key: str) -> Dict[str, Any]:
        """Fetch data from the API, retrying through the gateway's flapping.

        The EC API gateway in front of agrifood is load balanced and a
        minority of its nodes answer a perfectly valid resource path with a
        JSON 404 body ({"code":"404", ... "The requested resource is not
        available."}). Measured out of band: the exact URL below alternates
        200/404 request to request, ~10-25% 404, with occasional multi-minute
        windows where every request 404s. So a 404 here is NOT evidence the
        endpoint moved -- it is a bad node -- and the only correct handling is
        to re-issue the request until a healthy node answers.

        A 404 that survives every attempt is still raised, so a genuine
        endpoint removal stays a loud failure rather than silent data loss.
        """
        url = self.root_url + endpoint
        params = self.endpoints[params_key][1]
        last_error = None

        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.session.get(
                    url, params=params, headers=self.request_headers,
                    timeout=self.request_timeout
                )
                if response.status_code in self.retry_statuses:
                    last_error = requests.exceptions.HTTPError(
                        f"{response.status_code} Client Error: {response.reason} "
                        f"for url: {response.url}", response=response
                    )
                    logger.warning(
                        f"{params_key}: gateway returned {response.status_code} "
                        f"on attempt {attempt}/{self.max_attempts}"
                    )
                else:
                    response.raise_for_status()
                    return response.json()
            except (requests.exceptions.Timeout,
                    requests.exceptions.ConnectionError,
                    requests.exceptions.ChunkedEncodingError) as e:
                last_error = e
                logger.warning(
                    f"{params_key}: {type(e).__name__} on attempt "
                    f"{attempt}/{self.max_attempts}"
                )
            except requests.exceptions.RequestException as e:
                # Anything else (4xx we do not retry, malformed response) is a
                # real error -- surface it immediately.
                logger.error(f"Error fetching data from API: {str(e)}")
                raise

            if attempt < self.max_attempts:
                time.sleep(self.retry_backoff[min(attempt - 1,
                                                  len(self.retry_backoff) - 1)])

        logger.error(
            f"Error fetching data from API: {str(last_error)} "
            f"(persisted across {self.max_attempts} attempts)"
        )
        raise last_error

    def _process_beef_prices(self, data: Dict[str, Any]) -> pd.DataFrame:
        """Process beef prices data"""
        try:
            df = pd.DataFrame(data)
            df['price'] = pd.to_numeric(df['price'].str.replace('€', ''), errors='coerce')
            df['endDate'] = pd.to_datetime(df['endDate'], dayfirst=True)
            df['beginDate'] = pd.to_datetime(df['beginDate'], dayfirst=True)
            
            # Filter outliers by memberStateCode
            if 'memberStateCode' in df.columns:
                df = self._filter_outliers(df, 'price', ['memberStateCode'])
            else:
                df = self._filter_outliers(df, 'price')
                
            return df[['endDate', 'price', 'weekNumber', 'memberStateCode', 'memberStateName']]
        except Exception as e:
            logger.error(f"Error processing beef prices data: {str(e)}")
            raise

    def _process_beef_production(self, data: Dict[str, Any]) -> pd.DataFrame:
        """Process beef production data"""
        try:
            return pd.DataFrame(data)
        except Exception as e:
            logger.error(f"Error processing beef production data: {str(e)}")
            raise

    def _process_chicken_prices(self, data: Dict[str, Any]) -> pd.DataFrame:
        """Process chicken prices data"""
        try:
            df = pd.DataFrame(data)
            df['price'] = pd.to_numeric(df['price'].str.replace('€', ''), errors='coerce')
            
            # Filter outliers before pivoting
            if 'memberStateCode' in df.columns:
                df = self._filter_outliers(df, 'price', ['memberStateCode', 'productName'])
            else:
                df = self._filter_outliers(df, 'price', ['productName'])
            
            # Map product names to maintain backward compatibility
            product_name_map = {
                'Whole broiler (65%)': 'WholeBroiler',
                'Breast Fillet': 'BreastFillet',
                'Legs': 'Legs'
            }
            
            # Create a copy of productName with mappings applied
            df['mapped_product_name'] = df['productName'].map(lambda x: product_name_map.get(x, x))
            
            # Optimize pivot table operation
            df = pd.pivot_table(
                df,
                index=['beginDate', 'endDate', 'weekNumber', 'memberStateCode', 'memberStateName'],
                columns='mapped_product_name',
                values='price',
                aggfunc='mean'
            ).reset_index()
            
            product_cols = [col for col in df.columns if col not in ['beginDate', 'endDate', 'weekNumber', 'memberStateCode', 'memberStateName']]
            standard_cols = ['beginDate', 'endDate', 'weekNumber', 'memberStateCode', 'memberStateName']
            
            # Reorder columns to ensure consistency
            all_cols = standard_cols + product_cols
            df = df[all_cols]
            
            df['endDate'] = pd.to_datetime(df['endDate'], dayfirst=True)
            df['beginDate'] = pd.to_datetime(df['beginDate'], dayfirst=True)
            
            return df
        except Exception as e:
            logger.error(f"Error processing chicken prices data: {str(e)}")
            raise

    def _process_egg_prices(self, data: Dict[str, Any]) -> pd.DataFrame:
        """Process egg prices data"""
        try:
            df = pd.DataFrame(data)
            df['price'] = pd.to_numeric(df['price'].str.replace('€', ''), errors='coerce')
            df['endDate'] = pd.to_datetime(df['endDate'], dayfirst=True)
            df['beginDate'] = pd.to_datetime(df['beginDate'], dayfirst=True)
            
            # Filter outliers
            if 'memberStateCode' in df.columns:
                df = self._filter_outliers(df, 'price', ['memberStateCode', 'farmingMethod'])
            else:
                df = self._filter_outliers(df, 'price', ['farmingMethod'])
            
            # Optimize pivot table operation
            pivot_cols = ['endDate', 'marketingYear', 'weekNumber', 'memberStateCode', 'memberStateName']
            available_cols = [col for col in pivot_cols if col in df.columns]
            
            df = pd.pivot_table(
                df[[*available_cols, 'price', 'farmingMethod']],
                index=available_cols,
                columns='farmingMethod',
                values='price',
                aggfunc='mean'
            ).reset_index()
            
            df.columns = [col.replace(' ', '_') for col in df.columns]
            return df
        except Exception as e:
            logger.error(f"Error processing egg prices data: {str(e)}")
            raise

    def _process_chicken_production(self, data: Dict[str, Any]) -> pd.DataFrame:
        """Process chicken production data"""
        try:
            df = pd.DataFrame(data)
            df = df[df['animal'] == 'Chicken']
            
            # Create month mapping more efficiently
            month_map = dict(zip(
                ['January', 'February', 'March', 'April', 'May', 'June',
                 'July', 'August', 'September', 'October', 'November', 'December'],
                range(1, 13)
            ))
            
            df['monthNum'] = df['month'].map(month_map)
            df = df[['memberStateCode', 'memberStateName', 'year', 'tonnes',
                    'heads', 'kgPerHead', 'monthNum']]
            
            df['Date'] = pd.to_datetime(dict(year=df['year'], month=df['monthNum'], day=1))
            return df
        except Exception as e:
            logger.error(f"Error processing chicken production data: {str(e)}")
            raise

    def _save_data(self, df: pd.DataFrame, dataset_type: str) -> None:
        """Save the DataFrame to a CSV file"""
        try:
            output_dir = ensure_datasets_dir()
            output_path = output_dir / self.filenames[dataset_type]
            save_dataset(df, output_path, index=False)
            logger.info(f"Data saved to {output_path}")
        except Exception as e:
            logger.error(f"Error saving data: {str(e)}")
            raise

    def _process_data(self, data_type: str, data: Dict[str, Any]) -> Tuple[str, pd.DataFrame]:
        """Process data based on type"""
        processors = {
            'beef_prices': self._process_beef_prices,
            'beef_production': self._process_beef_production,
            'chicken_prices': self._process_chicken_prices,
            'chicken_production': self._process_chicken_production,
            'egg_prices': self._process_egg_prices
        }
        
        processor = processors.get(data_type)
        if not processor:
            raise ValueError(f"Unknown data type: {data_type}")
            
        return data_type, processor(data)

    def extract(self) -> Dict[str, pd.DataFrame]:
        """Main method to extract and process all datasets"""
        try:
            logger.info("Starting EU protein data extraction")
            start_time = time.time()
            
            results = {}
            
            # Fetch all data in parallel
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
                future_to_endpoint = {
                    executor.submit(self._fetch_data, endpoint, data_type): data_type
                    for data_type, (endpoint, _) in self.endpoints.items()
                }
                
                # Process results as they complete
                for future in concurrent.futures.as_completed(future_to_endpoint):
                    data_type = future_to_endpoint[future]
                    try:
                        data = future.result()
                        data_type, df = self._process_data(data_type, data)
                        self._save_data(df, data_type)
                        results[data_type] = df
                    except Exception as e:
                        logger.error(f"Error processing {data_type}: {str(e)}")
                        raise
            
            execution_time = time.time() - start_time
            logger.info(f"Successfully extracted all EU protein data in {execution_time:.2f} seconds")
            return results
            
        except Exception as e:
            logger.error(f"Failed to extract EU protein data: {str(e)}")
            raise

def _to_offline_long(dataset_type: str, df: pd.DataFrame) -> pd.DataFrame:
    """Reshape one EU-protein dataset into long format (date, value, dims).

    Each dataset is either weekly (price) or monthly (production). We pick
    the dataset's natural date column, then melt every numeric metric column
    into dims.metric + memberStateCode/memberStateName carry into dims.
    """
    if df.empty:
        return df

    work = df.copy()

    # Pick the date column per dataset
    if dataset_type in {"beef_prices", "chicken_prices", "egg_prices"}:
        work["date"] = pd.to_datetime(work.get("endDate"), errors="coerce").dt.date
    elif dataset_type == "chicken_production":
        work["date"] = pd.to_datetime(work.get("Date"), errors="coerce").dt.date
    elif dataset_type == "beef_production":
        # Beef production payload has year+month (variable shape); try common names
        if "Date" in work.columns:
            work["date"] = pd.to_datetime(work["Date"], errors="coerce").dt.date
        elif {"year", "month"}.issubset(work.columns):
            month_map = {m: i for i, m in enumerate(
                ["January","February","March","April","May","June",
                 "July","August","September","October","November","December"], start=1)}
            work["_m"] = work["month"].map(month_map) if work["month"].dtype == object else work["month"]
            work["date"] = pd.to_datetime(
                dict(year=work["year"], month=work["_m"], day=1), errors="coerce"
            ).dt.date
        else:
            return pd.DataFrame(columns=["date", "value", "dims"])

    # Build dim carriers
    dim_keys = [c for c in ("memberStateCode", "memberStateName") if c in work.columns]

    # Identify the metric columns: numeric cols that aren't part of the key
    key_cols = set(["date", "beginDate", "endDate", "Date", "weekNumber",
                    "marketingYear", "year", "month", "monthNum", "_m",
                    *dim_keys, "animal"])
    metric_cols = [c for c in work.columns
                   if c not in key_cols and pd.api.types.is_numeric_dtype(work[c])]
    if not metric_cols:
        return pd.DataFrame(columns=["date", "value", "dims"])

    long = (
        work[["date", *dim_keys, *metric_cols]]
        .melt(id_vars=["date", *dim_keys], value_vars=metric_cols,
              var_name="metric", value_name="value")
        .dropna(subset=["date", "value"])
    )

    def _mk_dims(row):
        d = {"metric": row["metric"]}
        for k in dim_keys:
            v = row[k]
            if pd.notna(v):
                d[k] = str(v)
        return d

    long["dims"] = long.apply(_mk_dims, axis=1)
    return long[["date", "value", "dims"]]


_SERIES_IDS = {
    "beef_prices":        "EU_PROTEIN_BEEF_PRICES",
    "beef_production":    "EU_PROTEIN_BEEF_PRODUCTION",
    "chicken_prices":     "EU_PROTEIN_CHICKEN_PRICES",
    "chicken_production": "EU_PROTEIN_CHICKEN_PRODUCTION",
    "egg_prices":         "EU_PROTEIN_EGG_PRICES",
}


def run():
    """Entry point for the extractor"""
    with track_run("eu_protein") as stats:
        try:
            extractor = EUProteinExtractor()
            results = extractor.extract()

            for dataset_type, df in results.items():
                series_id = _SERIES_IDS.get(dataset_type)
                if series_id is None:
                    continue
                long = _to_offline_long(dataset_type, df)
                if long.empty:
                    logger.info(f"{series_id}: no rows to record")
                    continue
                result = record_series(long, series_id=series_id,
                                       run_id=stats["run_id"])
                stats["rows_written"] += result.rows_written
                stats["rows_added"]   += result.rows_added
                stats["rows_revised"] += result.rows_revised
                logger.info(
                    f"{series_id}: wrote {result.rows_written}, "
                    f"added {result.rows_added}, revised {result.rows_revised}"
                )
            return results
        except Exception as e:
            logger.error(f"Error running EU protein extractor: {str(e)}")
            raise

if __name__ == "__main__":
    run()