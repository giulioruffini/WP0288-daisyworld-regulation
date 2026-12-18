// Local seasonal forcing with continuous demographic replacement.
// Rates are per unit of the WP0288 update clock. One hemisphere is integrated.
// The other follows the same autonomous law half a cycle out of phase.
#include <algorithm>
#include <cmath>
#include <vector>

constexpr double k = .003265, q = 20., nu = .1, Tstar = 295.5;
constexpr double sigma = 5.67e-8, scale = 917., meanL = 1.26;
constexpr double pi = 3.1415926535897932384626433832795;
using Vec = std::vector<double>;

inline double equilibrium(double A, double L) {
    return std::sqrt(std::sqrt(scale * L * (1.-A)/sigma));
}
inline double weight(double offset, double shade) {
    const double gap = offset-q*shade;
    return std::max(0.,1.-k*gap*gap);
}

struct Traits {
    int n, width;
    double cutoff;
    Vec a, w, birth, kernel;
    std::vector<int> lo,hi;
    Traits(int n_,const double* shades,int width_,const double* matrix,double limit)
        : n(n_),width(width_),cutoff(limit),a(shades,shades+n),w(n),birth(n),
          kernel(matrix,matrix+n*n),lo(n),hi(n) {
        for (int i=0;i<n;++i) {
            lo[i]=std::max(0,i-width);
            hi[i]=std::min(n,i+width+1);
        }
    }
    double mean(const Vec& y) const {
        double A=0.;
        for (int i=0;i<n;++i) A+=y[i]*a[i];
        return A;
    }
    double eligible(const Vec& y,double offset) {
        double sum=0.;
        for (int i=0;i<n;++i) {
            w[i]=y[i]*weight(offset,a[i]);
            sum+=w[i];
        }
        return sum;
    }
    void mutate(Vec& target) {
        if (width==0) {target=w;return;}
        for (int i=0;i<n;++i) {
            double u=0.;
            const double* row=kernel.data()+n*i;
            for (int j=lo[i];j<hi[i];++j) u+=row[j]*w[j];
            target[i]=u;
        }
    }
    // The last coordinate stores temperature if thermal relaxation is active.
    bool rate(const Vec& y,double L,double tau,Vec& f) {
        const double A=mean(y);
        const double target=equilibrium(A,L);
        const double T=tau>0?y[n]:target;
        f[n]=tau>0?(target-T)/tau:0.;
        const double sum=eligible(y,T-Tstar+q*A);
        if (sum<=cutoff) {
            for (int i=0;i<n;++i) f[i]=0.;
            return false; // no recruitment in this part of the season
        }
        mutate(birth);
        for (int i=0;i<n;++i) f[i]=nu*(birth[i]/sum-y[i]);
        return true;
    }
};

// A normalized recruitment law resolved within each seasonal cycle.
// Second-order midpoint integration for the distribution. A step is split
// into two or four if needed by selecting more phase points in the caller.
extern "C" int evolve(int n,const double* shades,const double* start,
                      int width,const double* matrix,double cutoff,
                      double P,double m,double tau,int years,int samples,
                      double* finish,double* trace,double* annual,const double* prescribed) {
    Traits traits(n,shades,width,matrix,cutoff);
    Vec y(start,start+n),mid(n+1),f(n+1);
    y.push_back(equilibrium(traits.mean(y),meanL));
    const double h=P/samples;
    Vec light(2*samples);
    for (int j=0;j<2*samples;++j)
        light[j]=prescribed?prescribed[j]:meanL+m*std::sin(pi*j/samples);
    int missing=0;
    for (int u=0;u<years;++u) {
        const double pre=traits.mean(y);
        int no_births=0;
        for (int j=0;j<samples;++j) {
            const double L=light[2*j];
            if (u==years-1) {
                const double A=traits.mean(y);
                const double T=tau>0?y[n]:equilibrium(A,L);
                trace[5*j]=L; trace[5*j+1]=A; trace[5*j+2]=T;
                trace[5*j+3]=traits.eligible(y,T-Tstar+q*A);
                trace[5*j+4]=y[0];
            }
            traits.rate(y,L,tau,f);
            for (int i=0;i<=n;++i) mid[i]=y[i]+.5*h*f[i];
            if (!traits.rate(mid,light[2*j+1],tau,f)) ++no_births;
            for (int i=0;i<=n;++i) y[i]+=h*f[i];
        }
        missing+=no_births;
        double mass=0.;
        for (int i=0;i<n;++i) {
            if (y[i]<-1.e-12 || !std::isfinite(y[i])) return -1;
            mass+=y[i];
        }
        if (std::abs(mass-1.)>1.e-8) return -2;
        for (int i=0;i<n;++i) y[i]/=mass;
        annual[3*u]=pre;
        annual[3*u+1]=traits.mean(y);
        annual[3*u+2]=double(no_births)/samples;
    }
    for (int i=0;i<n;++i) finish[i]=y[i];
    return missing;
}
