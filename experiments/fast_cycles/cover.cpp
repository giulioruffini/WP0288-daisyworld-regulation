// A mutating extension of the two area equations, with bare-ground albedo 0.5.
#include "../dynamics/seasonal_kernel.cpp"
constexpr double ground=.5, mortality=.30;

struct Cover : Traits {
    using Traits::Traits;
    double rhs(const Vec& y,double L,Vec& f) {
        double cover=0.;
        for(int i=0;i<n;++i)cover+=y[i];
        const double A=mean(y)+ground*(1.-cover);
        const double T=equilibrium(A,L);
        eligible(y,T-Tstar+q*A);
        mutate(birth);
        for(int i=0;i<n;++i) f[i]=(1.-cover)*birth[i]-mortality*y[i];
        return cover;
    }
};

// The first 28 cycles ramp. Each of the last 18 cycles has full amplitude.
// Track absolute area, then the distribution conditional on occupancy.
extern "C" int cover(int n,const double *shades,double *state,
                     int width,const double *matrix,double period,
                     double amp,int per,int cycles,double *profile,double *history) {
    Cover traits(n,shades,width,matrix,0.);
    Vec y(state,state+n),mid(n),f(n);
    const double h=period/per;
    for(int j=0;j<cycles*per;++j) {
        const double t=double(j)/per;
        const double L=meanL+amp*std::min(t/28.,1.)*std::sin(2*pi*(j%per)/per);
        const double L1=meanL+amp*std::min((t+1./per)/28.,1.)*std::sin(2*pi*((j+1)%per)/per);
        const double u=traits.rhs(y,L,f);
        if(u>1. || u<0. || !std::isfinite(u))return -1;
        history[j]=u;
        if(j>=(cycles-1)*per && j%(per/40)==0)
            std::copy(y.begin(),y.end(),profile+n*((j%per)/(per/40)));
        for(int i=0;i<n;++i)mid[i]=y[i]+h*f[i];
        traits.rhs(mid,L1,f);
        for(int i=0;i<n;++i)y[i]=.5*(y[i]+(mid[i]+h*f[i]));
    }
    for(int i=0;i<n;++i) {
        if(y[i]<0. || !std::isfinite(y[i]))return -2;
        state[i]=y[i];
    }
    return 0;
}
