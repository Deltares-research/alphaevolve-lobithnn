# basic data science modules
import numpy as np
import pandas as pd

from scipy import stats

# sklearn and scipy helper functions
from sklearn.preprocessing import StandardScaler
from scipy.signal import find_peaks

def _prepare_dataset(df, param, target):
  """
  select dataset based on input features and target
  df: dataframe to select from
  param: list of input stations
  target: list of target
  """
  df_sel = df[param + target] # make sure taget (lobith_q) at the end
  return df_sel


def _remove_peaks(lobith_q: pd.DataFrame):

  """Function to remove peaks from a time series, in this case """
  x = lobith_q.values
  prominence=None
  distance=22 # minimum distance
  threshold = (50, None)
  peaks, _ = find_peaks(x, prominence=prominence, distance=distance, threshold=threshold)
  valleys, _ = find_peaks(-x, prominence=prominence, distance=distance, threshold=threshold)
  pos_to_nan = np.concatenate([peaks, valleys])
  lobq_filter_peaks = lobith_q.copy()
  lobq_filter_peaks.iloc[pos_to_nan] = np.nan
  lobq_filter_peaks = lobq_filter_peaks.interpolate(limit=2)

  if lobq_filter_peaks.isna().sum() == 0:
    return lobq_filter_peaks
  else:
    raise ValueError("Interpolation did not fill all NaN values")


def _data_split(df, train_ratio, vali_ratio):
  """
  Split data into training, validation, and test
  df: dataframe to be splited
  train_ratio: eg 0.7
  vali_ratio: eg 0.2
  """
  n = len(df)
  train_df = df[0:int(n*train_ratio)]
  vali_df = df[int(n*train_ratio):int(n*(train_ratio+vali_ratio))]
  test_df = df[int(n*(train_ratio+vali_ratio)):]

  return train_df, vali_df, test_df


def _data_split_fix_test_period(df, train_ratio, vali_ratio, test_period):
  """
  Split data into training, validation, and test
  df: dataframe to be splited
  train_ratio: eg 0.7
  vali_ratio: eg 0.3
  test_period: fix the test period for comparison
  """
  if test_period is False:
    if train_ratio + vali_ratio >= 1.0:
      print ('Please choose another ratio!')
    else:
      n = len(df)
      train_df = df[0:int(n*train_ratio)]
      vali_df = df[int(n*train_ratio):int(n*(train_ratio+vali_ratio))]
      test_df = df[int(n*(train_ratio+vali_ratio)):]
  else:
    if train_ratio + vali_ratio != 1.0:
      print ('Please choose another ratio!')
    else:
      test_df = df[(df.index >= test_period[0]) & (df.index <= test_period[1])]
      rest_df = df[df.index < test_period[0]]
      n = len(rest_df)
      train_df = rest_df[0:int(n*train_ratio)]
      vali_df = rest_df[int(n*train_ratio):int(n*(train_ratio+vali_ratio))]

  return train_df, vali_df, test_df


def _data_scaling(train_df, vali_df, test_df):
  """
  train_df, vali_df, test_df: splited dataset from "Data split" step
  """
  # turn df to array
  train_array = train_df.values
  vali_array = vali_df.values
  test_array = test_df.values

  scaler = StandardScaler()
  train_scaled = scaler.fit_transform(train_array) # fit scaler on train dataset and scale train dataset
  vali_scaled = scaler.transform(vali_array) # transform vali data
  test_scaled = scaler.transform(test_array) # transform test data

  return train_scaled, vali_scaled, test_scaled, scaler


# define a function to back scale y values with shape(samples, 1)
def _back_scale(pred, T, var_tot, scaler):
    new_shape = (pred.shape[0]*pred.shape[1], var_tot)  # set the shape of the new array
    b = np.zeros(new_shape)  # create a new 2D numpy array with new_shape
    b[:, -1] = pred.reshape(-1)  # set the last variable to the values in the original array, because in original df target is at end
    b[:, 0:-1] = 0  # set the rest variables to 0
    pred_bs = scaler.inverse_transform(b)[:,-1].reshape(-1,T)
    return pred_bs


def _create_sequence(scaled_series, L, T):
    """
    Create sequences for model inputs and output
    L: length of look back window in hours (eg 6*24)
    T: prediction step in hours (eg 2*24)
    """
    X = [] # input features: param
    Y = [] # output target: lobith_q

    for t in range(L, len(scaled_series)+1-T): # think of t as forecast ini time
        x = scaled_series[t-L:t, 0:-1]
        X.append(x)
        y = scaled_series[t:t+T, -1]  # target lobith_q is the last column
        Y.append(y)

    # transform into arrays
    X = np.array(X)
    Y = np.array(Y)

    return X,Y


def _create_sequence_handle_nan(scaled_series, L, T):
    """
    Create sequences for model inputs and output
    If there are nan value in the sequences, they are not used for training
    L: length of look back window in hours (eg 6*24)
    T: prediction step in hours (eg 2*24)
    """
    X = [] # input features: param
    Y = [] # output target: lobith_q

    for t in range(L, len(scaled_series)+1-T): # think of t as forecast ini time
        x = scaled_series[t-L:t, 0:-1]
        y = scaled_series[t:t+T, -1]  # target lobith_q is the last column

        if np.isnan(x).any() or np.isnan(y).any():
          continue
        else:
          X.append(x)
          Y.append(y)

    # transform into arrays
    X = np.array(X)
    Y = np.array(Y)

    return X,Y


def _post_process(test_df, L, T, pred_backscale, y_test_backscale):
  """
  test_df: dataframe of test dataset, used to get the ini_time
  L: length of look back window, hours
  T: forecast horizon
  pred_backscale: numpy array of backscaled prediction results
  y_test_backscale: numpy array of backscaled true value from test dataset
  """
  # initialization time for pred_backscale
  ini_start=L
  ini_end=len(test_df.index.values)+1-T
  ini_time = test_df.index.values[ini_start:ini_end]

  # treat pred_backscale
  df_rs = pd.DataFrame(pred_backscale)
  df_rs['time'] = ini_time
  # use melt function to reshape dataframe
  df_rs_reshp = df_rs.melt(id_vars=['time'], var_name='lead_time', value_name='sim')
  # Shift time by 1 hour beforehand and increment lead_time by 1
  df_rs_reshp['time'] = pd.to_datetime(df_rs_reshp['time']) - pd.to_timedelta(1, unit='H')
  df_rs_reshp['lead_time'] = df_rs_reshp['lead_time'].astype(int) + 1
  # # add date_time as time plus lead_time
  # df_rs_reshp['date_time'] = df_rs_reshp['time'] + pd.to_timedelta(df_rs_reshp['lead_time'], unit='H')

  # treat y_test_backscale
  df_tr = pd.DataFrame(y_test_backscale)
  df_tr['time'] = ini_time
  df_tr_reshp = df_tr.melt(id_vars=['time'], var_name='lead_time', value_name='obs')
  df_tr_reshp['time'] = pd.to_datetime(df_tr_reshp['time']) - pd.to_timedelta(1, unit='H')
  df_tr_reshp['lead_time'] = df_tr_reshp['lead_time'].astype(int) + 1
  # df_tr_reshp['date_time'] = df_tr_reshp['time'] + pd.to_timedelta(df_tr_reshp['lead_time'], unit='H')

  # add true (obs) value to df_rs_reshp
  df_rs_reshp['obs']=df_tr_reshp['obs']
  
  # change dataframe format so to use evaluation metrics
  _df_rs_reshp = df_rs_reshp.set_index(["time", "lead_time"]).unstack(level=1).stack(level=1)

  return _df_rs_reshp


# define verification metrics
def _validate_inputs(obs, sim):
    if obs.shape != sim.shape:
        raise RuntimeError("Shapes of observations and simulations must match")

    if (len(obs.shape) > 1) and (obs.shape[1] > 1):
        raise RuntimeError("Metrics only defined for time series (1d or 2d with second dimension 1)")


def _mask_valid(obs, sim):
    # mask of invalid entries. NaNs in simulations can happen during validation/testing
    idx = (~sim.isnull()) & (~obs.isnull())

    obs = obs[idx]
    sim = sim[idx]

    return obs, sim


def nse(obs, sim):
  # verify inputs
  _validate_inputs(obs, sim)
  # get time series with only valid observations
  obs, sim = _mask_valid(obs, sim)
  
  numerator = ((sim - obs)**2).sum()
  denominator = ((obs - obs.mean())**2).sum()
  value = 1 - numerator / denominator
  return float(value)

def nse_log10(obs, sim):
  _validate_inputs(obs, sim)
  obs, sim = _mask_valid(obs, sim)
  numerator = ((np.log10(sim) - np.log10(obs))**2).sum()
  denominator = ((np.log10(obs) - (np.log10(obs)).mean())**2).sum()
  value = 1 - numerator / denominator
  return float(value)

def kge(obs, sim):
  _validate_inputs(obs, sim)
  obs, sim = _mask_valid(obs, sim)
  r, _ = stats.pearsonr(obs, sim)
  alpha = sim.std() / obs.std()
  beta = sim.mean() / obs.mean()
  value = (1 * (r - 1)**2 + 1 * (alpha - 1)**2 + 1 * (beta - 1)**2)
  return 1 - np.sqrt(float(value))

def nse_inverse(obs, sim):
  _validate_inputs(obs, sim)
  obs, sim = _mask_valid(obs, sim)
  numerator = ((1/sim - 1/obs)**2).sum()
  denominator = ((1/obs - (1/obs).mean())**2).sum()
  value = 1 - numerator / denominator
  return float(value)

def nse_ut(obs, sim, threshold=1200):
  _validate_inputs(obs, sim)
  obs, sim = _mask_valid(obs, sim)
  # find sim and obs under threshold
  idx = (obs<=threshold)
  obs = obs[idx]
  sim = sim[idx]

  numerator = ((sim - obs)**2).sum()
  denominator = ((obs - obs.mean())**2).sum()
  value = 1 - numerator / denominator
  return float(value)

def mae(obs, sim):
  _validate_inputs(obs, sim)
  obs, sim = _mask_valid(obs, sim)
  value = abs(sim - obs).mean()
  return float(value)

def ae_list(obs, sim):
  _validate_inputs(obs, sim)
  obs, sim = _mask_valid(obs, sim)
  value = abs(sim - obs)
  return value

def mae_std(obs, sim):
  _validate_inputs(obs, sim)
  obs, sim = _mask_valid(obs, sim)
  value = abs(sim - obs).std()
  return float(value)

def mape(obs, sim):
  _validate_inputs(obs, sim)
  obs, sim = _mask_valid(obs, sim)
  value = abs((obs-sim)/obs).mean()
  return float(value)

def ape_list(obs, sim):
  _validate_inputs(obs, sim)
  obs, sim = _mask_valid(obs, sim)
  value = abs((obs-sim)/obs)
  return value

def mape_std(obs, sim):
  _validate_inputs(obs, sim)
  obs, sim = _mask_valid(obs, sim)
  value = abs((obs-sim)/obs).std()
  return float(value)

def bias(obs, sim):
  _validate_inputs(obs, sim)
  obs, sim = _mask_valid(obs, sim)
  value = (sim-obs).mean()
  return float(value)

def evaluation_metrics(obs, sim):
  results = {
      'NSE': nse(obs, sim),
      'NSE_log10': nse_log10(obs, sim),
      'NSE_inverse': nse_inverse(obs, sim),
      'NSE_ut': nse_ut(obs, sim, threshold=1200),
      'KGE': kge(obs, sim),
      'MAE': mae(obs, sim),
      'AE_list': ae_list(obs, sim),
      'MAE_std': mae_std(obs, sim),
      'MAPE': mape(obs, sim),
      'APE_list': ape_list(obs, sim),
      'MAPE_std': mape_std(obs, sim),
      'BIAS': bias(obs, sim),
  }
  return results

def verification_metrics(df):
  """
  Compute verificaiton metrics for forecast and benchmarks regarding observation. Group by lead time and average over the whole time
  df: dataframe containing forecast, obs, benchmark_month, benchmark_persist
  returns: verification metrics for forecast, benchmarks, and skills for this df
  """
  metrics_for = df.groupby('lead_time').apply(lambda x: evaluation_metrics(x['obs'], x['sim']))
  df_metrics_for = pd.DataFrame(metrics_for.tolist())
  return df_metrics_for