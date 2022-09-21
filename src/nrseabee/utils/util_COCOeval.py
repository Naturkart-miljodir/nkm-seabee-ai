__author__ = 'tsungyi, modified by izzliu'

import numpy as np
import time
from collections import defaultdict
import copy

import pycocotools.mask as maskUtils

# %% PARAMS
class Params:
    def setDetParams(self):
        self.imgIds = []
        self.catIds = []
        self.useCats = 1
        self.iouThrs = [0.4, 0.8]
        self.recThrs = [0, 0.7]
        self.maxDets = [100]
        self.areaRng = [[0**2, 1e5**2]]#all
        self.areaRngLbl = ['all']
        self.has_score = True

    def __init__(self, iouType='bbox'):
        if iouType == 'segm' or iouType == 'bbox':
            self.setDetParams()
        else:
            raise Exception('iouType not supported')
        self.iouType = iouType

# %% EVAL
class COCOEval:
    def __init__(self, cocoGt=None, cocoDt=None, iouType='bbox'):
        if not iouType:
            print('iouType not specified. use default iouType segm')
        self.cocoGt   = cocoGt              # ground truth COCO API
        self.cocoDt   = cocoDt              # detections COCO API
        self.evalImgs = defaultdict(list)   # per-image per-category evaluation results [KxAxI] elements
        self.eval     = {}                  # accumulated evaluation results
        self._gts = defaultdict(list)       # gt for evaluation
        self._dts = defaultdict(list)       # dt for evaluation
        self.params = Params(iouType=iouType) # parameters
        self._paramsEval = {}               # parameters for evaluation
        self.stats = []                     # result summarization
        self.ious = {}                      # ious between all gts and dts
        if cocoGt is not None:
            self.params.imgIds = sorted(set(cocoGt.getImgIds()) & set(cocoDt.getImgIds()))
            self.params.catIds = sorted(cocoGt.getCatIds())


    def _prepare(self):
        '''
        Prepare ._gts and ._dts for evaluation based on params
        :return: None
        '''
        def _toMask(anns, coco):
            # modify ann['segmentation'] by reference
            for ann in anns:
                rle = coco.annToRLE(ann)
                ann['segmentation'] = rle

        p = self.params
        if p.useCats:
            gts=self.cocoGt.loadAnns(self.cocoGt.getAnnIds(imgIds=p.imgIds, catIds=p.catIds))
            dts=self.cocoDt.loadAnns(self.cocoDt.getAnnIds(imgIds=p.imgIds, catIds=p.catIds))
        else:
            gts=self.cocoGt.loadAnns(self.cocoGt.getAnnIds(imgIds=p.imgIds))
            dts=self.cocoDt.loadAnns(self.cocoDt.getAnnIds(imgIds=p.imgIds))

        # convert ground truth to mask if iouType == 'segm'
        if p.iouType == 'segm':
            _toMask(gts, self.cocoGt)
            _toMask(dts, self.cocoDt)
        # set ignore flag
        for gt in gts:
            gt['ignore'] = gt['ignore'] if 'ignore' in gt else 0
            gt['ignore'] = 'iscrowd' in gt and gt['iscrowd']

        if not p.has_score:
            for dt in dts:
                dt['score'] = 0.7

        self._gts = defaultdict(list)       # gt for evaluation
        self._dts = defaultdict(list)       # dt for evaluation
        for gt in gts:
            self._gts[gt['image_id'], gt['category_id']].append(gt)
        for dt in dts:
            self._dts[dt['image_id'], dt['category_id']].append(dt)

        self.evalImgs = defaultdict(list)   # per-image per-category evaluation results
        self.eval     = {}                  # accumulated evaluation results

    def computeIoU(self, imgId, catId):
        p = self.params
        if p.useCats:
            gt = self._gts[imgId,catId]
            dt = self._dts[imgId,catId]
        else:
            gt = [_ for cId in p.catIds for _ in self._gts[imgId,cId]]
            dt = [_ for cId in p.catIds for _ in self._dts[imgId,cId]]
        if len(gt) == 0 and len(dt) ==0:
            return []
        inds = np.argsort([-d['score'] for d in dt], kind='mergesort')
        dt = [dt[i] for i in inds]
        if len(dt) > p.maxDets[-1]:
            dt=dt[0:p.maxDets[-1]]

        if p.iouType == 'segm':
            g = [g['segmentation'] for g in gt]
            d = [d['segmentation'] for d in dt]
        elif p.iouType == 'bbox':
            g = [g['bbox'] for g in gt]
            d = [d['bbox'] for d in dt]
        else:
            raise Exception('unknown iouType for iou computation')

        # compute iou between each dt and gt region
        iscrowd = [int(o['iscrowd']) for o in gt]
        ious = maskUtils.iou(d,g,iscrowd)
        return ious


    def evaluateImg(self, imgId, catId, aRng, maxDet):
        '''
        perform evaluation for single category and image
        :return: dict (single image results)
        '''
        p = self.params
        if p.useCats:
            gt = self._gts[imgId,catId]
            dt = self._dts[imgId,catId]
        else:
            gt = [_ for cId in p.catIds for _ in self._gts[imgId,cId]]
            dt = [_ for cId in p.catIds for _ in self._dts[imgId,cId]]
        if len(gt) == 0 and len(dt) ==0:
            return None

        for g in gt:
            if g['ignore'] or (g['area']<aRng[0] or g['area']>aRng[1]):
                g['_ignore'] = 1
            else:
                g['_ignore'] = 0

        # sort dt highest score first, sort gt ignore last
        gtind = np.argsort([g['_ignore'] for g in gt], kind='mergesort')
        gt = [gt[i] for i in gtind]
        dtind = np.argsort([-d['score'] for d in dt], kind='mergesort')
        dt = [dt[i] for i in dtind[0:maxDet]]
        iscrowd = [int(_['iscrowd']) for _ in gt]
        # load computed ious
        ious = self.ious[imgId, catId][:, gtind] if len(self.ious[imgId, catId]) > 0 else self.ious[imgId, catId]

        T = len(p.iouThrs)
        G = len(gt)
        D = len(dt)
        gtm  = np.zeros((T,G))
        dtm  = np.zeros((T,D))
        gtIg = np.array([g['_ignore'] for g in gt])
        dtIg = np.zeros((T,D))
        if not len(ious)==0:
            for tind, t in enumerate(p.iouThrs):
                for dind, d in enumerate(dt):
                    # information about best match so far (m=-1 -> unmatched)
                    iou = min([t,1-1e-10])
                    m   = -1
                    for gind, g in enumerate(gt):
                        # if this gt already matched, and not a crowd, continue
                        if gtm[tind,gind] > 0 and not iscrowd[gind]:
                            continue
                        # if dt matched to reg gt, and on ignore gt, stop
                        if m > -1 and gtIg[m] == 0 and gtIg[gind] == 1:
                            break
                        # continue to next gt unless better match made
                        if ious[dind,gind] < iou:
                            continue
                        # if match successful and best so far, store appropriately
                        iou = ious[dind,gind]
                        m = gind
                    # if match made store id of match for both dt and gt
                    if m == -1:
                        continue
                    dtIg[tind,dind] = gtIg[m]
                    dtm[tind,dind]  = gt[m]['id']
                    gtm[tind,m]     = d['id']
        # set unmatched detections outside of area range to ignore
        a = np.array([d['area']<aRng[0] or d['area']>aRng[1] for d in dt]).reshape((1, len(dt)))
        dtIg = np.logical_or(dtIg, np.logical_and(dtm==0, np.repeat(a,T,0)))
        # store results for given image and category
        return {
                'image_id':     imgId,
                'category_id':  catId,
                'dtIds':        [d['id'] for d in dt],
                'gtIds':        [g['id'] for g in gt],
                'dtMatches':    dtm,
                'gtMatches':    gtm,
                'dtScores':     [d['score'] for d in dt],
                'gtIgnore':     gtIg,
                'dtIgnore':     dtIg,
            }

    def evaluate(self):
        '''
        Run per image evaluation on given images and store results (a list of dict) in self.evalImgs
        :return: None
        '''
        tic = time.time()
        print('Running per image evaluation...')
        p = self.params
        print('Evaluate annotation type *{}*'.format(p.iouType))
        p.imgIds = list(np.unique(p.imgIds))
        if p.useCats:
            p.catIds = list(np.unique(p.catIds))
        p.maxDets = sorted(p.maxDets)
        self.params = p

        self._prepare()
        # loop through images, area range, max detection number
        catIds = p.catIds if p.useCats else [-1]

        computeIoU = self.computeIoU
        self.ious = {(imgId, catId): computeIoU(imgId, catId) \
                        for imgId in p.imgIds
                        for catId in catIds}

        evaluateImg = self.evaluateImg
        # maxDet = p.maxDets[-1]
        self.evalImgs = [evaluateImg(imgId, catId, areaRng, p.maxDets[-1])
                 for catId in catIds
                 for areaRng in p.areaRng
                 for imgId in p.imgIds
             ]
        self._paramsEval = copy.deepcopy(self.params)
        toc = time.time()
        print('DONE (t={:0.2f}s).'.format(toc-tic))

    def accumulate(self, p = None):
        '''
        Accumulate per image evaluation results and store the result in self.eval
        :param p: input params for evaluation
        :return: None
        '''
        print('Accumulating evaluation results...')
        tic = time.time()
        assert self.evalImgs, 'Please run evaluate() first'
        if p is None:
            p = self.params
        p.catIds = p.catIds if p.useCats == 1 else [-1]
        T           = len(p.iouThrs)
        R           = len(p.recThrs)
        K           = len(p.catIds) if p.useCats else 1
        A           = len(p.areaRng)
        M           = len(p.maxDets)
        precision   = -np.ones((T,R,K,A,M)) # -1 for the precision of absent categories
        recall      = -np.ones((T,K,A,M))
        scores      = -np.ones((T,R,K,A,M))

        # create dictionary for future indexing
        _pe = self._paramsEval
        catIds = _pe.catIds if _pe.useCats else [-1]
        setK = set(catIds)
        setA = set(map(tuple, _pe.areaRng))
        setM = set(_pe.maxDets)
        setI = set(_pe.imgIds)
        # get inds to evaluate
        k_list = [i for i, _ in enumerate(p.catIds)  if _ in setK]
        m_list = [m for m in p.maxDets if m in setM]
        a_list = [i for i, _ in enumerate(map(lambda x: tuple(x), p.areaRng)) if _ in setA]
        i_list = [i for i, _ in enumerate(p.imgIds)  if _ in setI]
        I0 = len(_pe.imgIds)
        A0 = len(_pe.areaRng)
        # retrieve E at each category, area range, and max number of detections
        for k, k0 in enumerate(k_list):
            Nk = k0*A0*I0
            for a, a0 in enumerate(a_list):
                Na = a0*I0
                E = [self.evalImgs[Nk + Na + i] for i in i_list]
                E = [e for e in E if not e is None]
                if not E:
                    continue
                for m, maxDet in enumerate(m_list):
                    dtScores = np.concatenate([e['dtScores'][0:maxDet] for e in E])

                    # different sorting method generates slightly different results.
                    # mergesort is used to be consistent as Matlab implementation.
                    inds = np.argsort(-dtScores, kind='mergesort')
                    dtScoresSorted = dtScores[inds]

                    dtm  = np.concatenate([e['dtMatches'][:,0:maxDet] for e in E], axis=1)[:,inds]
                    dtIg = np.concatenate([e['dtIgnore'][:,0:maxDet]  for e in E], axis=1)[:,inds]
                    gtIg = np.concatenate([e['gtIgnore'] for e in E])
                    npig = np.count_nonzero(gtIg==0 )
                    if npig == 0:
                        continue
                    tps = np.logical_and(               dtm,  np.logical_not(dtIg) )
                    fps = np.logical_and(np.logical_not(dtm), np.logical_not(dtIg) )

                    tp_sum = np.cumsum(tps, axis=1).astype(dtype=float)
                    fp_sum = np.cumsum(fps, axis=1).astype(dtype=float)
                    for t, (tp, fp) in enumerate(zip(tp_sum, fp_sum)):
                        tp = np.array(tp)
                        fp = np.array(fp)
                        nd = len(tp)
                        rc = tp / npig
                        pr = tp / (fp+tp+np.spacing(1))
                        pr_q  = np.zeros((R,))# recThrs
                        sc_q = np.zeros((R,))

                        if nd:
                            recall[t,k,a,m] = rc[-1]
                        else:
                            recall[t,k,a,m] = 0

                        pr = pr.tolist()
                        pr_q = pr_q.tolist()

                        # for nd = 0: fails silent
                        for i in range(nd-1, 0, -1):
                            if pr[i] > pr[i-1]:
                                pr[i-1] = pr[i]

                        inds = np.searchsorted(rc, p.recThrs, side='left')# sort according recThrs
                        try:
                            for ri, ind in enumerate(inds):
                                pr_q[ri] = pr[ind]
                                sc_q[ri] = dtScoresSorted[ind]
                        except:
                            pass
                        precision[t,:,k,a,m] = np.array(pr_q)
                        scores[t,:,k,a,m] = np.array(sc_q)
        self.eval = {
            'params': p,
            'counts': [T, R, K, A, M],
            'precision': precision,
            'recall':   recall,
            'scores': scores,
        }
        toc = time.time()
        print('DONE (t={:0.2f}s).'.format( toc-tic))

    def summarize(self, iouThr=None, areaRngLbl='all', maxDets=100):
        '''
        Compute M.Precision, M.Recall, M.F1 for the iouThrs, areaRngLbl and maxDet specified. Save the scores as self.stats and print out.
        iouThrs: None, use p.iouThrs
        '''
        def _get_mean(s):
            if len(s[s>-1])==0:
                mean_s = -1
            else:
                mean_s = np.mean(s[s>-1])
            return mean_s

        assert self.eval, 'Please run accumulate() first'
        p = self.params
        aind = [i for i, _ in enumerate(p.areaRngLbl) if _ == areaRngLbl]
        mind = [i for i, _ in enumerate(p.maxDets) if _ == maxDets]
        prec = self.eval['precision']
        recl = self.eval['recall']
        if iouThr is not None:
            tind = np.where(np.array(p.iouThrs) == iouThr)[0]
            prec = prec[tind,:,:,aind,mind]
            recl = recl[tind,:,aind,mind]
        else:
            prec = prec[:,:,:,aind,mind]
            recl = recl[:,:,aind,mind]

        m_prec = _get_mean(prec)
        m_recl = _get_mean(recl)
        m_f1 = 2 * m_prec * m_recl / (m_prec + m_recl + np.spacing(1))
        self.stats = [m_prec, m_recl, m_f1]

        iStr = '@[IoU={:<9} | area={:<4} | maxDets={:<2d} ] -- M.Prec:{:0.5f}, M.Recl:{:0.5f}, M.F1:{:0.5f}'
        iouStr = '{:0.2f}:{:0.2f}'.format(p.iouThrs[0], p.iouThrs[-1]) if iouThr is None else '{:0.2f}'.format(iouThr)

        self.string_stats = iStr.format(iouStr, areaRngLbl, maxDets, self.stats[0], self.stats[1], self.stats[2])
        print(self.string_stats)

    def __str__(self):
        print(self.string_stats)

# %% ARGS
if __name__ == "__main__":
    from pycocotools.coco import COCO
    import pandas as pd
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Calculate evaluation metrics (Precision, Recall, F1) from cocoGT and cocoDT.")
    parser.add_argument("-cocoGT", required=True, type=str, help="/path/to/cocoGT.json")
    parser.add_argument("-cocoDT", required=True, type=str, help="/path/to/cocoDT.json")
    parser.add_argument("-iouType", required=True, default="bbox",type=str, help="if not given, default is: bbox")
    parser.add_argument("-has_score", required=True, default=False, type=bool, help="if not given, default is False")
    parser.add_argument("-iouThrs", required=False, nargs="+", type=float, help="if not given, defaults is [0.4,0.8]")
    parser.add_argument("-imgIds", required=False, nargs="+", type=int, help="if not given, use common imgIds")
    args = parser.parse_args()

    fpath_DT = Path(args.cocoDT)

    cocoGT = COCO(args.cocoGT)
    cocoDT = COCO(args.cocoDT)
    Eval = COCOEval(cocoGT, cocoDT, iouType=args.iouType)

    if args.has_score:
        Eval.params.has_score = args.has_score
    if args.iouThrs:
        Eval.params.iouThrs = args.iouThrs
    if args.imgIds:
        Eval.params.imgIds = args.imgIds

    Eval.evaluate()
    Eval.accumulate()

    prec = Eval.eval['precision']
    recl = Eval.eval['recall']
    prec_class = np.squeeze(np.mean(np.mean(prec, axis=0), axis=0))
    recl_class = np.squeeze(np.mean(recl, axis=0))

    names = [_["name"] for _ in cocoGT.loadCats(Eval.params.catIds)]
    dict_score = {k: [p, r] for k, p, r in zip(names, prec_class, recl_class)}

    df_score = pd.DataFrame.from_dict(dict_score, orient="index").transpose()
    df_score.rename(index={0: "precision", 1: "recall"}, inplace=True)
    fpath_score = fpath_DT.parent / ("score_" + fpath_DT.stem + ".txt")
    with open(fpath_score, "w") as f:
        f.write(df_score.to_string())
        print(df_score)
        print(f"score saved: {fpath_score}")
