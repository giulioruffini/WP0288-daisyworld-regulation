// Resolve 800 replacement opportunities per unit time. Every draw is from
// the pre-event population. The uniform proposal is accepted with probability
// equal to reproductive weight, which is always in [0,1].
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

constexpr double k=.003265, q=20., opt=295.5, S=917., sig=5.67e-8;
constexpr double pi=3.1415926535897932384626433832795;
constexpr int sites=8000, rate=800;

struct Stream {
    std::mt19937_64 gen;
    bool spare=false;
    double second=0.;
    explicit Stream(uint64_t seed) : gen(seed) {}
    double u() {return ((gen()>>12)+0.5)*0x1.0p-52;}
    int site() {return int(sites*u());}
    double normal() {
        if (spare) {spare=false;return second;}
        const double r=std::sqrt(-2.*std::log(u())),theta=2*pi*u();
        spare=true;
        second=r*std::sin(theta);
        return r*std::cos(theta);
    }
};

inline double temp(double L,double A) {
    return std::sqrt(std::sqrt(S*L*(1.-A)/sig));
}

extern "C" int events(double *a,int seed,double m,int per,double tau,int time,
                      double* profiles,double* info) {
    // Separate streams keep death and mutation draws paired across treatments.
    Stream death(8910000ULL+seed),parent(8920000ULL+seed),mut(8930000ULL+seed);
    std::vector<double> levels(per),w(sites);
    for (int j=0;j<per;++j) levels[j]=1.26+m*std::sin(2*pi*j/per);
    const int steps=time*rate;
    const double factor=tau>0?std::exp(-1./(rate*tau)):0.;
    double mu=std::accumulate(a,a+sites,0.)/sites;
    double T=temp(1.26,mu),skipped_late=0.;
    int skipped=0,fallback=0;
    for (int i=0;i<steps;++i) {
        const int phase=i%per;
        const double L=levels[phase];
        if (!tau) T=temp(L,mu);
        if (i>=steps/2) {
            profiles[2*phase]+=mu;
            profiles[2*phase+1]+=T;
        }
        const double offset=T+q*mu-opt;
        int idx=-1;
        for (int j=0;j<128;++j) {
            const int cand=parent.site();
            const double d=offset-q*a[cand];
            if (parent.u() < 1.-k*d*d) {idx=cand;break;}
        }
        if (idx<0) {
            // Recover an exact draw from the CDF after 128 rejections.
            ++fallback;
            double sum=0.;
            for (int j=0;j<sites;++j) {
                double d=offset-q*a[j];
                sum+=std::max(0.,1.-k*d*d);
                w[j]=sum;
            }
            if (sum>1.e-9) {
                idx=std::upper_bound(w.begin(),w.end(),sum*parent.u())-w.begin();
                if (idx==sites) return -1;
            }
        }
        const int gone=death.site();
        const double change=.008*mut.normal();
        if (idx<0) {
            ++skipped;
            if (i>=steps/2) ++skipped_late;
        } else {
            const double child=std::clamp(a[idx]+change,0.,1.);
            mu+=(child-a[gone])/sites;
            a[gone]=child;
        }
        if (tau) T=factor*T+(1.-factor)*temp(L,mu);
    }
    const double exact=std::accumulate(a,a+sites,0.)/sites;
    if (std::abs(mu-exact)>1.e-10) return -2;
    for (int j=0;j<2*per;++j) profiles[j]*=double(2*per)/steps;
    info[0]=skipped_late;
    info[1]=fallback;
    return skipped;
}
