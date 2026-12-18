"""Independent count of groups from albedo histograms."""
import numpy as np


def independent_counts(hist):
    """The smoothed heights here are scaled by four to keep the arithmetic integral."""
    assert hist.shape[1]==40 and (hist.sum(1)==8000).all()
    counts=hist.astype(np.int32)
    heights=2*counts+counts[:,np.r_[0,0:39]]+counts[:,np.r_[1:40,39]]
    is_peak=((heights>np.c_[np.full(len(heights),-1),heights[:,:-1]])&
             (heights>=np.c_[heights[:,1:],np.full(len(heights),-1)])&
             (20*heights>heights.max(axis=1,keepdims=True)))
    totals=np.c_[np.zeros(len(hist)),counts.cumsum(1)]
    answer=[]
    for h,idx,prefix in zip(heights,is_peak,totals):
        peaks=list(np.flatnonzero(idx))
        j=0
        while j<len(peaks)-1:
            lo,hi=peaks[j:j+2]
            if 20*h[lo:hi+1].min()>13*min(h[lo],h[hi]):
                peaks.pop(j if h[lo]<h[hi] else j+1)
                j=max(0,j-1)
            else:
                j+=1
        boundary=[0]+[i+1+int(np.argmin(h[i:k+1])) for i,k in zip(peaks,peaks[1:])]+[40]
        answer.append(sum(prefix[q]-prefix[p]>=240 for p,q in zip(boundary,boundary[1:])))
    return np.array(answer)
