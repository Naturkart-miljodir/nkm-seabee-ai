import numpy as np
import matplotlib.pyplot as plt

def pcfa_spectrum(data, break_pts_set):
    #data:  n_bands
    n_bpts = len(break_pts_set)
    # n_samples = data.shape[0]
    n_bands = data.shape[0]
    data_r = np.zeros((n_bands))

    for k in range(0, n_bpts):
        if k == 0:
            data_m = data[0:break_pts_set[0]]
            if break_pts_set[k] > 0:
                data_r[0:break_pts_set[0]] = data_m.mean()
            else:
                data_r[0] = data_m
        else:
            if (break_pts_set[k]-break_pts_set[k-1]) > 1:
                data_m = data[break_pts_set[k-1]:break_pts_set[k]]
                data_r[break_pts_set[k-1]:break_pts_set[k]] = data_m.mean()
            else:
                data_m = data[break_pts_set[k]]
                data_r[break_pts_set[k]] = data_m

    return data_r

# ______________________________________________________________________________
#  Name         : subset_pcfa
#  Description  : Feature reduction using the PCFA method
#  Input        : data - input data set (n_bands x n_samples  or n_rows x n_cols x n_bands)
#				: break_pts_set 
#
#  Return value : band reduced data
#______________________________________________________________________________
def subset_pcfa(data, break_pts_set):
    # data: n_bands x n_samples  or n_rows x n_cols x n_bands
    n_bpts = len(break_pts_set)
    if len(data.shape)>2:
        data_r = np.zeros((n_bpts, data.shape[1], data.shape[2])).astype(np.float32)
    else:
        data_r = np.zeros((n_bpts, data.shape[1])).astype(np.float32)

    for k in range(0, n_bpts):
        if k == 0:
            if break_pts_set[k] > 0:
                data_m = data[0:break_pts_set[0], :]
                data_r[k] = data_m.mean(axis=0)
            else:
                data_r[k] = data[0]
        else:
            if (break_pts_set[k]-break_pts_set[k-1]) > 1:
                data_m = data[break_pts_set[k-1]:break_pts_set[k], ...]
                data_r[k] = data_m.mean(axis=0)
            else:
                data_m = data[break_pts_set[k-1], ...]
                data_r[k] = data[break_pts_set[k-1]]

    return data_r


# ______________________________________________________________________________
#  Name         : optimal_band_merging
#  Description  : Estimate the optimal band merging using the PCFA method
#  Input        : data - input data set (n_bands x n_samples)
#				: n_features - number of break points
#
#  Return value : break_pts_set - break point set
#______________________________________________________________________________
def optimal_band_merging(data, n_features):

    n_bands = data.shape[0]
    break_pts_set = np.zeros((n_features)) + (n_bands - 1)

    b_arr = np.zeros((n_features, n_bands))
    rkm = np.zeros((n_features, n_bands))

    #Determine B(1,m) 0 <= m <= M-1
    for m in range(0, n_bands):
        data_m = data[0:m, :]
        mu = data_m.mean(axis=0)
        mu = np.repeat(np.expand_dims(mu, 1), m, axis=1).T
        b_arr[0, m] = np.sum((data_m - mu)**2)

    # Determine B(k,m) 0< k <= m <= M-1
    for m in range(1, n_bands)  :
        p = min([m, n_features - 1])
        for k in range(1, p+1):
            tmp_arr = np.zeros(((m-1)-(k-1)+1))
            d_arr = np.zeros((m-(k-1)+1))
            for r in range(k-1, m):
                data_m = data[r:m, :]
                mu = data_m.mean(axis=0)
                mu = np.repeat(np.expand_dims(mu, 1), data_m.shape[0], axis=1).T
                rr = r - (k - 1)
                d_arr[rr] = np.sum((data_m - mu)**2)
            for r in range(k-1, m):
                rr = r - (k - 1)
                tmp_arr[rr] = b_arr[k-1, r] + d_arr[rr]
            b_arr[k , m] = tmp_arr.min()
            idx = np.where(tmp_arr == tmp_arr.min())[0][0]
            rkm[k, m] = idx + (k - 1)


    # Determine the breakpoints
    r = n_bands - 1
    jk = np.zeros((n_features)).astype(int)
    for k in range(0, n_features):

        jk[n_features - 1 - k] = rkm[n_features - k - 1, r]
        r = jk[n_features - 1 - k]

    if n_features>2:
        break_pts_set[0:n_features-1] = jk[1:n_features]
    else:
        break_pts_set[0] = jk[1]
    break_pts_set[-1] = n_bands

    return break_pts_set.astype(int)


