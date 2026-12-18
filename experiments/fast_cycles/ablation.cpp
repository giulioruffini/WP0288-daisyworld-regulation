// Factorial tests of two changes from the area model. Coordinates are normalized
// shade frequencies and total cover. The intermediate cases are interventions.
#include "../dynamics/seasonal_kernel.cpp"
constexpr double death=.30;

struct Model : Traits {
    bool vacancies,ground;
    double share;
    using Traits::Traits;
    double rhs(const Vec& y,double L,Vec& f) {
        const double u=y[n];
        const double A=ground ? .5+u*(mean(y)-.5) : mean(y);
        const double T=equilibrium(A,L);
        const double wbar=eligible(y,T-Tstar+q*A);
        f[n]=u*((1.-u)*wbar-death*(share<0.?1.:1.-share));
        if (vacancies && wbar<=cutoff) {
            for(int i=0;i<n;++i)f[i]=0.;
        } else {
            mutate(birth);
            const double paired=(share>0. && wbar>cutoff)?share*death/wbar:0.;
            const double coeff=vacancies? death/wbar:1.-u+paired;
            for(int i=0;i<n;++i)f[i]=coeff*(birth[i]-wbar*y[i]);
        }
        return wbar;
    }
};
extern "C" int contrast(int n,const double *shades,double *state,
                         int width,const double *matrix,double period,
                         double amp,int per,int cycles,double *profile,double *history,
                         int vacancy,int ground,double cutoff,double share) {
    Model traits(n,shades,width,matrix,cutoff);
    traits.vacancies=vacancy; traits.ground=ground; traits.share=share;
    Vec y(state,state+n+1),mid(n+1),f(n+1);
    const double h=period/per;
    int missing=0;
    for(int j=0;j<cycles*per;++j) {
        const double t=double(j)/per;
        const double L=meanL+amp*std::min(t/28.,1.)*std::sin(2*pi*(j%per)/per);
        const double L1=meanL+amp*std::min((t+1./per)/28.,1.)*std::sin(2*pi*((j+1)%per)/per);
        const double w=traits.rhs(y,L,f);
        if(w<=cutoff)++missing;
        if(y[n]>1. || y[n]<0. || !std::isfinite(y[n]))return -1;
        history[j]=y[n];
        if(j>=(cycles-1)*per && j%(per/40)==0)
            std::copy(y.begin(),y.end(),profile+(n+1)*((j%per)/(per/40)));
        for(int i=0;i<=n;++i)mid[i]=y[i]+h*f[i];
        traits.rhs(mid,L1,f);
        double total=0.;
        for(int i=0;i<n;++i) {
            y[i]=.5*(y[i]+(mid[i]+h*f[i]));
            total+=y[i];
        }
        y[n]=.5*(y[n]+mid[n]+h*f[n]);
        if(std::abs(total-1.)>1.e-8)return -3;
        for(int i=0;i<n;++i)y[i]/=total;
    }
    for(int i=0;i<=n;++i) {
        if(y[i]<0. || !std::isfinite(y[i]))return -2;
        state[i]=y[i];
    }
    return missing;
}
