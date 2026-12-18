// SSPRK2 uses convex combinations of nonnegative forward steps.
// A mid-step pulse of recruitment cannot create a negative tail.
#include "../dynamics/seasonal_kernel.cpp"
extern "C" int joint(int n,const double *shades,double *state,
                     int width,const double *matrix,double cutoff,
                     double h,int steps,const double *L) {
    Traits traits(n,shades,width,matrix,cutoff);
    Vec y(state,state+n),mid(n+1),f(n+1);
    y.push_back(0.);
    int missing=0;
    for (int j=0;j<steps;++j) {
        if (!traits.rate(y,L[j],0.,f)) ++missing;
        for(int i=0;i<n;++i) mid[i]=y[i]+h*f[i];
        traits.rate(mid,L[j+1],0.,f);
        for(int i=0;i<n;++i) y[i]=.5*(y[i]+(mid[i]+h*f[i]));
    }
    double sum=0.;
    for(int i=0;i<n;++i) {
        if(y[i]<0. || !std::isfinite(y[i])) return -1;
        sum+=y[i];
    }
    if(std::abs(1.-sum)>1.e-8) return -2;
    for(int i=0;i<n;++i) state[i]=y[i]/sum;
    return missing;
}
