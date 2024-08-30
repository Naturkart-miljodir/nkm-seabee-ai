import numpy as np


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
def optimal_band_merging_org(data, n_features):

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


def get_piecewise_constant_breakpoints(data, max_breakpoints):
    # A more-or-less auto-translated (chatgpt) version of AJ's original MATLAB code
    M, N = data.shape
    if max_breakpoints == 0:
        max_breakpoints = N

    # Store the representation error for every sub-block in D
    D = np.zeros((N, N))
    for s in range(1, N):
        for r in range(s):
            D[r, s] = np.sum(np.var(data[:, r:s + 1], axis=1)) * (s - r + 1)  # Square representation error

    # Create and fill in the B and rStar matrices
    B = np.zeros((max_breakpoints, N))
    for n in range(N):
        B[0, n] = D[0, n]

    rStar = -np.ones((max_breakpoints, N), dtype=int)

    for n in range(1, N):
        for k in range(1, min(n, max_breakpoints)):
            minD = np.finfo(float).max
            for r in range(k - 1, n):
                h = D[r + 1, n] if r + 1 < N else 0
                if B[k - 1, r] + h < minD:
                    minD = B[k - 1, r] + h
                    rStar[k, n] = r
            B[k, n] = minD

    # Work backwards to obtain the optimal cuts
    breakpoints = -np.ones((max_breakpoints, N), dtype=int)
    for kk in range(max_breakpoints):
        k = kk
        p = N - 1
        nBPoints = 0
        while k > 0:
            pPre = rStar[k, p]
            breakpoints[kk, nBPoints] = pPre
            nBPoints += 1
            k -= 1
            if pPre < 1:
                break
            p = pPre

    return breakpoints


# ______________________________________________________________________________
#  Name         : optimal_band_merging
#  Description  : Estimate the optimal band merging using MSE-optimal band merging
#  Input        : data - input data set (n_bands x n_samples)
#				: n_features - number of break points
#
#  Return value : break_pts_set - break point set
# ______________________________________________________________________________
def optimal_band_merging(data, n_features):
    if n_features <= 1:
        return [data.shape[1]]

    n_bands = data.shape[0]
    all_breakpoints = get_piecewise_constant_breakpoints(data.T, n_features)

    break_pts_set = all_breakpoints[n_features - 1, 0:n_features - 1][::-1] + 1
    break_pts_set = np.append(break_pts_set, n_bands)  # Append the end point as final breakpoint

    return break_pts_set
