import numpy as np


def expand_codes_to_all_levels(dataset_codes, dataset_classes): 

    lev1_in_lev2_codes = [int(str(c)[:2]) for c in dataset_codes if len(str(c)) == 4]
    
    for (code, cl) in zip(dataset_codes, dataset_classes):
        if len(str(code)) == 2:
            if not code in lev1_in_lev2_codes:
                dataset_codes += [int(str(code) + "99")]
                dataset_classes += [str(cl) + "_2"]


    lev2_in_lev3_codes = [int(str(c)[:4]) for c in dataset_codes if len(str(c)) == 6]
    for (code, cl) in zip(dataset_codes, dataset_classes):
        if len(str(code)) == 4:
            if not code in lev2_in_lev3_codes:
                dataset_codes += [int(str(code) + "99")]
                dataset_classes += [str(cl) + "_3"]

    arg_sort_codes = np.argsort(dataset_codes)
    dataset_classes = [dataset_classes[i] for i in arg_sort_codes]
    dataset_codes = [dataset_codes[i] for i in arg_sort_codes]

    return dataset_codes, dataset_classes            



def create_class_hierarchy_matrix(codes):
    classes = np.array(codes)
    n_classes = classes.shape[0]
    class_mat = np.identity(n_classes, dtype=int)


    class_down = (classes/10**2).astype(int)
    ind_down = [np.where(classes == ind)[0][0] 
                for ind in class_down[class_down > 0]]
    ind_ident = [np.where(classes == ind)[0][0]
                 for ind in classes[classes >= 1000]]
    class_mat[ind_down, ind_ident] = 1


    class_ddown = (class_down/10**2).astype(int)
    ind_down = [np.where(classes == ind)[0][0] 
                for ind in class_ddown[class_ddown > 0]]
    ind_ident = [np.where(classes == ind)[0][0]
                 for ind in classes[classes >= 100000]]
    class_mat[ind_down, ind_ident] = 1


    return class_mat
