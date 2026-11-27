"""Feature engineering from scalar t-2 context and bounded calendar history."""
import math

import numpy as np
import pandas as pd

_DAYS_IN_MONTH = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _days_in_month(year, month):
    if month == 2 and (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)):
        return 29.0
    return float(_DAYS_IN_MONTH[month])


def _num(val):
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _stats(vals):
    n = len(vals)
    if n == 0:
        return math.nan, math.nan, math.nan, math.nan
    mean = sum(vals) / n
    vmin = min(vals)
    vmax = max(vals)
    if n < 2:
        return mean, math.nan, vmin, vmax
    var = sum((v - mean) ** 2 for v in vals) / n
    return mean, math.sqrt(var), vmin, vmax


def _median(vals):
    n = len(vals)
    if n == 0:
        return math.nan
    s = sorted(vals)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return math.nan
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        dx = x - mean_x
        num += dx * (y - mean_y)
        den += dx * dx
    return num / den if den > 0.0 else math.nan


def _safe_div(a, b):
    if a is None or b is None or math.isnan(a) or math.isnan(b) or b <= 0.0:
        return math.nan
    return a / b


def build_features(frame):
    out = frame.drop(columns='history', errors='ignore').copy()
    for col in out.select_dtypes(exclude='number'):
        values = out[col].astype('string')
        out[col] = values.astype(object).where(values.notna(), np.nan)

    n = len(frame)
    feature_names = [
        'days_in_forecast_month', 'days_in_m2',
        'hist_len', 'hist_max_months_ago', 'hist_gap_cnt', 'hist_cnt_3m', 'hist_cnt_6m',
        'hist_zero_pet_cnt', 'hist_pos_pet_cnt', 'hist_low_tef_cnt_6m',
        'pet_m3', 'pet_m4', 'pet_m5', 'pet_m6', 'pet_m8', 'pet_m12', 'pet_m13',
        'tef_m2', 'tef_m3', 'tef_m4', 'uptime_m2', 'uptime_mean_6m',
        'pet_rate_m2', 'pet_rate_m3', 'pet_rate_m4', 'pet_rate_m5', 'pet_rate_m6', 'pet_rate_m12',
        'projected_pet_m2',
        'pet_mean_3m', 'pet_std_3m', 'pet_min_3m', 'pet_max_3m',
        'pet_mean_6m', 'pet_std_6m', 'pet_min_6m', 'pet_max_6m', 'pet_cv_6m', 'pet_range_ratio_6m',
        'pet_mean_12m', 'pet_std_12m', 'pet_max_12m', 'months_since_max_pet',
        'tef_mean_3m', 'tef_mean_6m', 'tef_median_6m', 'tef_max_6m', 'tef_std_6m', 'tef_min_6m',
        'tef_mean_12m', 'tef_ewm', 'tef_diff_m2_mean6', 'tef_ratio_m2_mean6', 'tef_ratio_m2_m3',
        'tef_diff_m2_ewm', 'tef_ratio_m2_ewm',
        'pet_rate_mean_3m', 'pet_rate_mean_6m', 'pet_rate_median_6m', 'pet_rate_std_6m', 'pet_rate_cv_6m',
        'pet_rate_mean_12m', 'pet_rate_max_12m',
        'pet_rate_w3m', 'pet_rate_w6m', 'pet_rate_w12m',
        'pet_rate_mid_4_6m', 'pet_rate_old_7_12m',
        'pet_ewm', 'pet_rate_ewm',
        'pet_diff_m2_m3', 'pet_diff_m2_mean3', 'pet_diff_m2_mean6',
        'pet_ratio_m2_m3', 'pet_ratio_m2_mean6', 'pet_ratio_3m_6m', 'pet_ratio_m2_max12',
        'pet_rate_diff_m2_m3', 'pet_rate_ratio_m2_m3', 'pet_rate_accel_3m',
        'pet_rate_ratio_m2_mean6', 'pet_rate_ratio_recent_mid', 'pet_rate_ratio_mid_old',
        'prev_pet_before_m2', 'prev_rate_before_m2', 'prev_gap_months',
        'pet_rate_diff_m2_prev', 'pet_rate_ratio_m2_prev',
        'pet_slope_6m', 'pet_slope_12m', 'pet_log_slope_6m', 'pet_rate_slope_6m',
        'pet_rate_log_slope_3m', 'pet_rate_log_slope_6m', 'pet_rate_log_slope_12m',
        'pet_rate_hyperbolic_slope_6m', 'exp_rate_proj_m2',
        'res_cal_scale', 'res_proj_m2', 'res_tef_norm_proj', 'res_rate_m2_tef_max6',
        'res_rate3m_proj', 'res_rate3m_tef6', 'res_wrate3m_proj', 'res_wrate6m_proj',
        'res_wrate3m_tef_ewm', 'res_ewm_proj', 'res_exp_proj_3m', 'res_exp_proj_6m',
        'res_med_rate6m_proj', 'res_med_rate6m_tef_ewm',
        'gas_m2', 'gas_mean_3m', 'gas_mean_6m', 'gas_rate_m2', 'gas_rate_w3m', 'gas_rate_w6m',
        'agua_m2', 'agua_mean_3m', 'agua_mean_6m', 'agua_rate_m2', 'agua_rate_w6m',
        'liquid_rate_m2', 'liquid_rate_w6m', 'liquid_rate_ratio_m2_w6m',
        'gor_m2', 'gor_mean_3m', 'gor_mean_6m', 'gor_ratio_m2_6m', 'gor_diff_m2_6m', 'gor_slope_6m',
        'water_cut_m2', 'water_cut_mean_3m', 'water_cut_mean_6m', 'water_cut_diff_m2_6m', 'water_cut_slope_6m',
        'extraccion_changed_3m', 'estado_changed_3m',
        'hist_unique_extraccion', 'hist_unique_estado',
    ]
    cols = {name: np.full(n, np.nan, dtype=np.float64) for name in feature_names}

    if 'history' not in frame.columns or n == 0:
        return pd.concat([out, pd.DataFrame(cols, index=frame.index)], axis=1)

    histories = frame['history'].tolist()
    last_pets = frame['last_prod_pet'].tolist() if 'last_prod_pet' in frame.columns else [None] * n
    years = frame['forecast_year'].tolist() if 'forecast_year' in frame.columns else [None] * n
    months = frame['forecast_month'].tolist() if 'forecast_month' in frame.columns else [None] * n
    base_extr = frame['tipoextraccion'].tolist() if 'tipoextraccion' in frame.columns else [None] * n
    base_est = frame['tipoestado'].tolist() if 'tipoestado' in frame.columns else [None] * n

    for i in range(n):
        y_val = _num(years[i])
        m_val = _num(months[i])
        yi = None
        mi = None
        dim = math.nan
        dim_m2 = math.nan
        if y_val is not None and m_val is not None:
            yc = int(y_val)
            mc = int(m_val)
            if 1 <= mc <= 12 and 1900 <= yc <= 2100:
                yi = yc
                mi = mc
                dim = _days_in_month(yi, mi)
                m2 = mi - 2
                y2 = yi
                if m2 <= 0:
                    m2 += 12
                    y2 -= 1
                dim_m2 = _days_in_month(y2, m2)
        cols['days_in_forecast_month'][i] = dim
        cols['days_in_m2'][i] = dim_m2

        hist = histories[i]
        hist_iter = () if (hist is None or isinstance(hist, float)) else hist

        pet_by_m = {}
        tef_by_m = {}
        gas_by_m = {}
        agua_by_m = {}
        rate_by_m = {}
        extr_by_m = {}
        est_by_m = {}

        pet_3, pet_6, pet_12 = [], [], []
        tef_3, tef_6, tef_12 = [], [], []
        rate_3, rate_6, rate_12 = [], [], []
        gas_3, gas_6 = [], []
        agua_3, agua_6 = [], []
        uptime_6 = []
        pet_sum_3 = 0.0
        pet_sum_6 = 0.0
        gas_sum_3 = 0.0
        gas_sum_6 = 0.0
        agua_sum_3 = 0.0
        agua_sum_6 = 0.0

        wpet_3, wtef_3 = 0.0, 0.0
        wpet_6, wtef_6 = 0.0, 0.0
        wpet_12, wtef_12 = 0.0, 0.0
        wpet_mid, wtef_mid = 0.0, 0.0
        wpet_old, wtef_old = 0.0, 0.0
        wgas_3, wtef_g3 = 0.0, 0.0
        wgas_6, wtef_g6 = 0.0, 0.0
        wagua_6, wtef_a6 = 0.0, 0.0
        wliq_6, wtef_l6 = 0.0, 0.0

        pet_ewm_num, pet_ewm_den = 0.0, 0.0
        rate_ewm_num, rate_ewm_den = 0.0, 0.0
        tef_ewm_num, tef_ewm_den = 0.0, 0.0

        xs_pet_6, ys_pet_6 = [], []
        xs_pet_12, ys_pet_12 = [], []
        xs_log_6, ys_log_6 = [], []
        xs_rate_6, ys_rate_6 = [], []
        xs_rlog_3, ys_rlog_3 = [], []
        xs_rlog_6, ys_rlog_6 = [], []
        xs_rlog_12, ys_rlog_12 = [], []
        xs_hyp_6, ys_hyp_6 = [], []
        xs_gor_6, ys_gor_6 = [], []
        xs_wc_6, ys_wc_6 = [], []

        hist_len = 0
        cnt_3m = 0
        cnt_6m = 0
        max_m = -1
        zero_cnt = 0
        pos_cnt = 0
        low_tef_cnt_6 = 0
        max_pet_val = -1.0
        max_pet_m = math.nan
        uniq_extr = set()
        uniq_est = set()

        for rec in hist_iter:
            if not isinstance(rec, dict):
                continue
            ma_num = _num(rec.get('months_ago'))
            if ma_num is None:
                continue
            ma = int(ma_num)
            if ma < 2 or ma > 13:
                continue

            hist_len += 1
            if ma > max_m:
                max_m = ma
            if ma <= 4:
                cnt_3m += 1
            if ma <= 7:
                cnt_6m += 1

            w = 0.65 ** (ma - 2)
            pet = _num(rec.get('prod_pet'))
            gas = _num(rec.get('prod_gas'))
            agua = _num(rec.get('prod_agua'))
            tef = _num(rec.get('tef'))
            extr = rec.get('tipoextraccion')
            est = rec.get('tipoestado')

            if isinstance(extr, str) and extr:
                extr_by_m[ma] = extr
                uniq_extr.add(extr)
            if isinstance(est, str) and est:
                est_by_m[ma] = est
                uniq_est.add(est)

            if pet is not None:
                pet_by_m[ma] = pet
                pet_12.append(pet)
                pet_ewm_num += w * pet
                pet_ewm_den += w
                xs_pet_12.append(-float(ma))
                ys_pet_12.append(pet)
                if pet == 0.0:
                    zero_cnt += 1
                elif pet > 0.0:
                    pos_cnt += 1
                if pet > max_pet_val:
                    max_pet_val = pet
                    max_pet_m = float(ma)
                if ma <= 4:
                    pet_3.append(pet)
                    pet_sum_3 += pet
                if ma <= 7:
                    pet_6.append(pet)
                    pet_sum_6 += pet
                    xs_pet_6.append(-float(ma))
                    ys_pet_6.append(pet)
                    if pet >= 0.0:
                        xs_log_6.append(-float(ma))
                        ys_log_6.append(math.log1p(pet))

            if tef is not None:
                tef_by_m[ma] = tef
                tef_12.append(tef)
                tef_ewm_num += w * tef
                tef_ewm_den += w
                if ma <= 4:
                    tef_3.append(tef)
                if ma <= 7:
                    tef_6.append(tef)
                    if tef < 25.0:
                        low_tef_cnt_6 += 1
                    if yi is not None:
                        mk = mi - ma
                        yk = yi
                        while mk <= 0:
                            mk += 12
                            yk -= 1
                        uptime_6.append(tef / _days_in_month(yk, mk))

            if pet is not None and tef is not None and tef > 0.0:
                r = pet / tef
                rate_by_m[ma] = r
                rate_12.append(r)
                wpet_12 += pet
                wtef_12 += tef
                rate_ewm_num += w * r
                rate_ewm_den += w
                if r > 0.0:
                    xs_rlog_12.append(-float(ma))
                    ys_rlog_12.append(math.log(r))
                if ma <= 4:
                    rate_3.append(r)
                    wpet_3 += pet
                    wtef_3 += tef
                    if r > 0.0:
                        xs_rlog_3.append(-float(ma))
                        ys_rlog_3.append(math.log(r))
                if ma <= 7:
                    rate_6.append(r)
                    wpet_6 += pet
                    wtef_6 += tef
                    xs_rate_6.append(-float(ma))
                    ys_rate_6.append(r)
                    if r > 0.0:
                        xs_rlog_6.append(-float(ma))
                        ys_rlog_6.append(math.log(r))
                        xs_hyp_6.append(-math.log(float(ma)))
                        ys_hyp_6.append(math.log(r))
                if 5 <= ma <= 7:
                    wpet_mid += pet
                    wtef_mid += tef
                elif ma >= 8:
                    wpet_old += pet
                    wtef_old += tef

            if gas is not None:
                gas_by_m[ma] = gas
                if ma <= 4:
                    gas_3.append(gas)
                    gas_sum_3 += gas
                    if tef is not None and tef > 0.0:
                        wgas_3 += gas
                        wtef_g3 += tef
                if ma <= 7:
                    gas_6.append(gas)
                    gas_sum_6 += gas
                    if tef is not None and tef > 0.0:
                        wgas_6 += gas
                        wtef_g6 += tef
                    if pet is not None and pet > 0.0 and gas >= 0.0:
                        xs_gor_6.append(-float(ma))
                        ys_gor_6.append(math.log1p(gas * 1000.0 / pet))

            if agua is not None:
                agua_by_m[ma] = agua
                if ma <= 4:
                    agua_3.append(agua)
                    agua_sum_3 += agua
                if ma <= 7:
                    agua_6.append(agua)
                    agua_sum_6 += agua
                    if tef is not None and tef > 0.0:
                        wagua_6 += agua
                        wtef_a6 += tef
                        if pet is not None:
                            wliq_6 += pet + agua
                            wtef_l6 += tef
                    if pet is not None and (pet + agua) > 0.0:
                        xs_wc_6.append(-float(ma))
                        ys_wc_6.append(agua / (pet + agua))

        cols['hist_len'][i] = float(hist_len)
        cols['hist_max_months_ago'][i] = float(max_m) if max_m >= 2 else math.nan
        cols['hist_gap_cnt'][i] = float((max_m - 1) - hist_len) if max_m >= 2 else math.nan
        cols['hist_cnt_3m'][i] = float(cnt_3m)
        cols['hist_cnt_6m'][i] = float(cnt_6m)
        cols['hist_zero_pet_cnt'][i] = float(zero_cnt)
        cols['hist_pos_pet_cnt'][i] = float(pos_cnt)
        cols['hist_low_tef_cnt_6m'][i] = float(low_tef_cnt_6)

        lp_raw = _num(last_pets[i])
        lp_val = lp_raw if lp_raw is not None else math.nan
        pet_m2 = pet_by_m.get(2)
        if pet_m2 is None:
            pet_m2 = lp_val

        for lag in (3, 4, 5, 6, 8, 12, 13):
            if lag in pet_by_m:
                cols[f'pet_m{lag}'][i] = pet_by_m[lag]

        tef_m2 = tef_by_m.get(2, math.nan)
        tef_m3 = tef_by_m.get(3, math.nan)
        tef_m4 = tef_by_m.get(4, math.nan)
        cols['tef_m2'][i] = tef_m2
        cols['tef_m3'][i] = tef_m3
        cols['tef_m4'][i] = tef_m4
        cols['uptime_m2'][i] = _safe_div(tef_m2, dim_m2)
        cols['uptime_mean_6m'][i], _, _, _ = _stats(uptime_6)

        rate_m2 = rate_by_m.get(2, math.nan)
        if math.isnan(rate_m2) and not math.isnan(pet_m2) and not math.isnan(tef_m2) and tef_m2 > 0.0:
            rate_m2 = pet_m2 / tef_m2
        rate_m3 = rate_by_m.get(3, math.nan)
        rate_m4 = rate_by_m.get(4, math.nan)
        cols['pet_rate_m2'][i] = rate_m2
        cols['pet_rate_m3'][i] = rate_m3
        cols['pet_rate_m4'][i] = rate_m4
        cols['pet_rate_m5'][i] = rate_by_m.get(5, math.nan)
        cols['pet_rate_m6'][i] = rate_by_m.get(6, math.nan)
        cols['pet_rate_m12'][i] = rate_by_m.get(12, math.nan)
        proj_m2 = rate_m2 * dim if (not math.isnan(rate_m2) and not math.isnan(dim)) else math.nan
        cols['projected_pet_m2'][i] = proj_m2

        p_mean_3, p_std_3, p_min_3, p_max_3 = _stats(pet_3)
        p_mean_6, p_std_6, p_min_6, p_max_6 = _stats(pet_6)
        p_mean_12, p_std_12, _, p_max_12 = _stats(pet_12)
        cols['pet_mean_3m'][i] = p_mean_3
        cols['pet_std_3m'][i] = p_std_3
        cols['pet_min_3m'][i] = p_min_3
        cols['pet_max_3m'][i] = p_max_3
        cols['pet_mean_6m'][i] = p_mean_6
        cols['pet_std_6m'][i] = p_std_6
        cols['pet_min_6m'][i] = p_min_6
        cols['pet_max_6m'][i] = p_max_6
        cols['pet_cv_6m'][i] = _safe_div(p_std_6, p_mean_6)
        if not math.isnan(p_max_6) and not math.isnan(p_min_6):
            cols['pet_range_ratio_6m'][i] = _safe_div(p_max_6 - p_min_6, p_mean_6)
        cols['pet_mean_12m'][i] = p_mean_12
        cols['pet_std_12m'][i] = p_std_12
        cols['pet_max_12m'][i] = p_max_12
        cols['months_since_max_pet'][i] = max_pet_m

        t_mean_3, _, _, _ = _stats(tef_3)
        t_mean_6, t_std_6, t_min_6, t_max_6 = _stats(tef_6)
        t_mean_12, _, _, _ = _stats(tef_12)
        t_med_6 = _median(tef_6)
        t_ewm = tef_ewm_num / tef_ewm_den if tef_ewm_den > 0.0 else math.nan
        cols['tef_mean_3m'][i] = t_mean_3
        cols['tef_mean_6m'][i] = t_mean_6
        cols['tef_median_6m'][i] = t_med_6
        cols['tef_max_6m'][i] = t_max_6
        cols['tef_std_6m'][i] = t_std_6
        cols['tef_min_6m'][i] = t_min_6
        cols['tef_mean_12m'][i] = t_mean_12
        cols['tef_ewm'][i] = t_ewm
        if not math.isnan(tef_m2) and not math.isnan(t_mean_6):
            cols['tef_diff_m2_mean6'][i] = tef_m2 - t_mean_6
        cols['tef_ratio_m2_mean6'][i] = _safe_div(tef_m2, t_mean_6)
        cols['tef_ratio_m2_m3'][i] = _safe_div(tef_m2, tef_m3)
        if not math.isnan(tef_m2) and not math.isnan(t_ewm):
            cols['tef_diff_m2_ewm'][i] = tef_m2 - t_ewm
        cols['tef_ratio_m2_ewm'][i] = _safe_div(tef_m2, t_ewm)

        r_mean_3, _, _, _ = _stats(rate_3)
        r_mean_6, r_std_6, _, _ = _stats(rate_6)
        r_med_6 = _median(rate_6)
        r_mean_12, _, _, r_max_12 = _stats(rate_12)
        cols['pet_rate_mean_3m'][i] = r_mean_3
        cols['pet_rate_mean_6m'][i] = r_mean_6
        cols['pet_rate_median_6m'][i] = r_med_6
        cols['pet_rate_std_6m'][i] = r_std_6
        cols['pet_rate_cv_6m'][i] = _safe_div(r_std_6, r_mean_6)
        cols['pet_rate_mean_12m'][i] = r_mean_12
        cols['pet_rate_max_12m'][i] = r_max_12

        wrate_3 = _safe_div(wpet_3, wtef_3)
        wrate_6 = _safe_div(wpet_6, wtef_6)
        wrate_12 = _safe_div(wpet_12, wtef_12)
        wrate_mid = _safe_div(wpet_mid, wtef_mid)
        wrate_old = _safe_div(wpet_old, wtef_old)
        cols['pet_rate_w3m'][i] = wrate_3
        cols['pet_rate_w6m'][i] = wrate_6
        cols['pet_rate_w12m'][i] = wrate_12
        cols['pet_rate_mid_4_6m'][i] = wrate_mid
        cols['pet_rate_old_7_12m'][i] = wrate_old

        pet_ewm = pet_ewm_num / pet_ewm_den if pet_ewm_den > 0.0 else math.nan
        rate_ewm = rate_ewm_num / rate_ewm_den if rate_ewm_den > 0.0 else math.nan
        cols['pet_ewm'][i] = pet_ewm
        cols['pet_rate_ewm'][i] = rate_ewm

        pet_m3 = pet_by_m.get(3, math.nan)
        if not math.isnan(pet_m2) and not math.isnan(pet_m3):
            cols['pet_diff_m2_m3'][i] = pet_m2 - pet_m3
        if not math.isnan(pet_m2) and not math.isnan(p_mean_3):
            cols['pet_diff_m2_mean3'][i] = pet_m2 - p_mean_3
        if not math.isnan(pet_m2) and not math.isnan(p_mean_6):
            cols['pet_diff_m2_mean6'][i] = pet_m2 - p_mean_6

        cols['pet_ratio_m2_m3'][i] = _safe_div(pet_m2, pet_m3)
        cols['pet_ratio_m2_mean6'][i] = _safe_div(pet_m2, p_mean_6)
        cols['pet_ratio_3m_6m'][i] = _safe_div(p_mean_3, p_mean_6)
        cols['pet_ratio_m2_max12'][i] = _safe_div(pet_m2, p_max_12)

        if not math.isnan(rate_m2) and not math.isnan(rate_m3):
            cols['pet_rate_diff_m2_m3'][i] = rate_m2 - rate_m3
            if not math.isnan(rate_m4):
                cols['pet_rate_accel_3m'][i] = (rate_m2 - rate_m3) - (rate_m3 - rate_m4)
        cols['pet_rate_ratio_m2_m3'][i] = _safe_div(rate_m2, rate_m3)
        cols['pet_rate_ratio_m2_mean6'][i] = _safe_div(rate_m2, r_mean_6)
        cols['pet_rate_ratio_recent_mid'][i] = _safe_div(wrate_3, wrate_mid)
        cols['pet_rate_ratio_mid_old'][i] = _safe_div(wrate_mid, wrate_old)

        prev_ma = None
        for k in range(3, 14):
            if k in pet_by_m:
                prev_ma = k
                break
        if prev_ma is not None:
            cols['prev_pet_before_m2'][i] = pet_by_m[prev_ma]
            cols['prev_gap_months'][i] = float(prev_ma - 2)
            prev_r = rate_by_m.get(prev_ma, math.nan)
            cols['prev_rate_before_m2'][i] = prev_r
            if not math.isnan(rate_m2) and not math.isnan(prev_r):
                cols['pet_rate_diff_m2_prev'][i] = rate_m2 - prev_r
            cols['pet_rate_ratio_m2_prev'][i] = _safe_div(rate_m2, prev_r)

        cols['pet_slope_6m'][i] = _ols_slope(xs_pet_6, ys_pet_6)
        cols['pet_slope_12m'][i] = _ols_slope(xs_pet_12, ys_pet_12)
        cols['pet_log_slope_6m'][i] = _ols_slope(xs_log_6, ys_log_6)
        cols['pet_rate_slope_6m'][i] = _ols_slope(xs_rate_6, ys_rate_6)
        rlog_slope_3 = _ols_slope(xs_rlog_3, ys_rlog_3)
        rlog_slope_6 = _ols_slope(xs_rlog_6, ys_rlog_6)
        cols['pet_rate_log_slope_3m'][i] = rlog_slope_3
        cols['pet_rate_log_slope_6m'][i] = rlog_slope_6
        cols['pet_rate_log_slope_12m'][i] = _ols_slope(xs_rlog_12, ys_rlog_12)
        cols['pet_rate_hyperbolic_slope_6m'][i] = _ols_slope(xs_hyp_6, ys_hyp_6)

        exp_proj = math.nan
        if not math.isnan(rate_m2) and not math.isnan(rlog_slope_6) and not math.isnan(dim):
            clamped_slope = max(-0.75, min(0.35, rlog_slope_6))
            exp_proj = rate_m2 * math.exp(2.0 * clamped_slope) * dim
            cols['exp_rate_proj_m2'][i] = exp_proj

        exp_proj_3 = math.nan
        if not math.isnan(rate_m2) and not math.isnan(rlog_slope_3) and not math.isnan(dim):
            clamped_slope_3 = max(-0.75, min(0.35, rlog_slope_3))
            exp_proj_3 = rate_m2 * math.exp(2.0 * clamped_slope_3) * dim

        if not math.isnan(lp_val):
            if not math.isnan(dim) and not math.isnan(dim_m2) and dim_m2 > 0.0:
                cols['res_cal_scale'][i] = lp_val * (dim / dim_m2 - 1.0)
            if not math.isnan(proj_m2):
                cols['res_proj_m2'][i] = proj_m2 - lp_val
            if not math.isnan(rate_m2) and not math.isnan(t_mean_6):
                cols['res_tef_norm_proj'][i] = rate_m2 * t_mean_6 - lp_val
            if not math.isnan(rate_m2) and not math.isnan(t_max_6):
                cols['res_rate_m2_tef_max6'][i] = rate_m2 * t_max_6 - lp_val
            if not math.isnan(r_mean_3) and not math.isnan(dim):
                cols['res_rate3m_proj'][i] = r_mean_3 * dim - lp_val
            if not math.isnan(r_mean_3) and not math.isnan(t_mean_6):
                cols['res_rate3m_tef6'][i] = r_mean_3 * t_mean_6 - lp_val
            if not math.isnan(wrate_3) and not math.isnan(dim):
                cols['res_wrate3m_proj'][i] = wrate_3 * dim - lp_val
            if not math.isnan(wrate_6) and not math.isnan(dim):
                cols['res_wrate6m_proj'][i] = wrate_6 * dim - lp_val
            if not math.isnan(wrate_3) and not math.isnan(t_ewm):
                cols['res_wrate3m_tef_ewm'][i] = wrate_3 * t_ewm - lp_val
            if not math.isnan(rate_ewm) and not math.isnan(dim):
                cols['res_ewm_proj'][i] = rate_ewm * dim - lp_val
            if not math.isnan(exp_proj_3):
                cols['res_exp_proj_3m'][i] = exp_proj_3 - lp_val
            if not math.isnan(exp_proj):
                cols['res_exp_proj_6m'][i] = exp_proj - lp_val
            if not math.isnan(r_med_6) and not math.isnan(dim):
                cols['res_med_rate6m_proj'][i] = r_med_6 * dim - lp_val
            if not math.isnan(r_med_6) and not math.isnan(t_ewm):
                cols['res_med_rate6m_tef_ewm'][i] = r_med_6 * t_ewm - lp_val

        gas_m2 = gas_by_m.get(2, math.nan)
        agua_m2 = agua_by_m.get(2, math.nan)
        cols['gas_m2'][i] = gas_m2
        cols['gas_mean_3m'][i], _, _, _ = _stats(gas_3)
        cols['gas_mean_6m'][i], _, _, _ = _stats(gas_6)
        cols['gas_rate_m2'][i] = _safe_div(gas_m2, tef_m2)
        cols['gas_rate_w3m'][i] = _safe_div(wgas_3, wtef_g3)
        cols['gas_rate_w6m'][i] = _safe_div(wgas_6, wtef_g6)

        cols['agua_m2'][i] = agua_m2
        cols['agua_mean_3m'][i], _, _, _ = _stats(agua_3)
        cols['agua_mean_6m'][i], _, _, _ = _stats(agua_6)
        cols['agua_rate_m2'][i] = _safe_div(agua_m2, tef_m2)
        cols['agua_rate_w6m'][i] = _safe_div(wagua_6, wtef_a6)

        liq_rate_m2 = _safe_div(pet_m2 + agua_m2, tef_m2) if (not math.isnan(pet_m2) and not math.isnan(agua_m2)) else math.nan
        liq_rate_w6m = _safe_div(wliq_6, wtef_l6)
        cols['liquid_rate_m2'][i] = liq_rate_m2
        cols['liquid_rate_w6m'][i] = liq_rate_w6m
        cols['liquid_rate_ratio_m2_w6m'][i] = _safe_div(liq_rate_m2, liq_rate_w6m)

        gor_m2 = _safe_div(gas_m2 * 1000.0, pet_m2) if not math.isnan(gas_m2) else math.nan
        gor_3m = _safe_div(gas_sum_3 * 1000.0, pet_sum_3) if gas_3 and pet_3 else math.nan
        gor_6m = _safe_div(gas_sum_6 * 1000.0, pet_sum_6) if gas_6 and pet_6 else math.nan
        cols['gor_m2'][i] = gor_m2
        cols['gor_mean_3m'][i] = gor_3m
        cols['gor_mean_6m'][i] = gor_6m
        cols['gor_ratio_m2_6m'][i] = _safe_div(gor_m2, gor_6m)
        if not math.isnan(gor_m2) and not math.isnan(gor_6m):
            cols['gor_diff_m2_6m'][i] = gor_m2 - gor_6m
        cols['gor_slope_6m'][i] = _ols_slope(xs_gor_6, ys_gor_6)

        wc_m2 = _safe_div(agua_m2, pet_m2 + agua_m2) if (not math.isnan(agua_m2) and not math.isnan(pet_m2)) else math.nan
        wc_3m = _safe_div(agua_sum_3, pet_sum_3 + agua_sum_3) if (agua_3 and pet_3) else math.nan
        wc_6m = _safe_div(agua_sum_6, pet_sum_6 + agua_sum_6) if (agua_6 and pet_6) else math.nan
        cols['water_cut_m2'][i] = wc_m2
        cols['water_cut_mean_3m'][i] = wc_3m
        cols['water_cut_mean_6m'][i] = wc_6m
        if not math.isnan(wc_m2) and not math.isnan(wc_6m):
            cols['water_cut_diff_m2_6m'][i] = wc_m2 - wc_6m
        cols['water_cut_slope_6m'][i] = _ols_slope(xs_wc_6, ys_wc_6)

        ref_extr = extr_by_m.get(2) or (base_extr[i] if isinstance(base_extr[i], str) else None)
        prev_extrs = [extr_by_m[m] for m in (3, 4) if m in extr_by_m]
        if ref_extr and prev_extrs:
            cols['extraccion_changed_3m'][i] = 1.0 if any(e != ref_extr for e in prev_extrs) else 0.0

        ref_est = est_by_m.get(2) or (base_est[i] if isinstance(base_est[i], str) else None)
        prev_ests = [est_by_m[m] for m in (3, 4) if m in est_by_m]
        if ref_est and prev_ests:
            cols['estado_changed_3m'][i] = 1.0 if any(e != ref_est for e in prev_ests) else 0.0

        cols['hist_unique_extraccion'][i] = float(len(uniq_extr))
        cols['hist_unique_estado'][i] = float(len(uniq_est))

    feat_df = pd.DataFrame(cols, index=frame.index)
    return pd.concat([out, feat_df], axis=1)
