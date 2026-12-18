// The same event streams and normalized selection as in the earlier seasonal extension.
#include "../dynamics/seasonal_events.cpp"

// hist: rows of 30 bins, before the switch and at the end of each decade.
// stats: sum and sum of squares plus the count and total albedo of light daisies.
// profile: late phase average of irradiance, albedo and temperature.
static int simulate_residual(double *a,int seed,double seasonal,double decadal,
                             double tau,double phase,int years,double *hist,
                             double *stats,double *profile,double *record,
                             int count,const int *ages,double *copies,int *missed) {
    int saved=0;
    constexpr int per=10*rate;
    const int steps=years*rate;
    if (steps%(2*per)) return -1;
    Stream death(8910000ULL+seed),parent(8920000ULL+seed),mut(8930000ULL+seed);
    std::vector<double> levels(per),w(sites);
    for (int j=0;j<per;++j) {
        const double year=std::sin(2*pi*(j%rate)/rate+phase);
        const double decade=std::sin(2*pi*j/per+phase);
        // Preserve the same floating-point inputs as the archived single cycle.
        levels[j]=decadal==0 ? 1.26+seasonal*year :
                  (1.26+decadal*decade)*(1.+seasonal/1.26*year);
    }
    const double factor=tau>0?std::exp(-1./(rate*tau)):0.;
    double mu=std::accumulate(a,a+sites,0.)/sites;
    double T=temp(1.26,mu);
    int skipped=0,late=0,fallback=0;
    double min_a=1.,max_a=0.;
    for (int i=0;i<=steps;++i) {
        if (i%per==0) {
            const int row=i/per;
            // Measuring copies has no effect on the event streams.
            if (saved<count && row==ages[saved]) {
                std::copy(a,a+sites,copies+saved*sites);
                missed[saved++]=skipped;
            }
            auto h=hist+30*row;
            auto s=stats+4*row;
            min_a=1.; max_a=0.;
            for (int j=0;j<sites;++j) {
                const double x=a[j];
                ++h[std::min(29,int(x*30))];
                s[0]+=x; s[1]+=x*x;
                if (x>=.5) {s[2]+=1.;s[3]+=x;}
                min_a=std::min(min_a,x);max_a=std::max(max_a,x);
            }
            if (std::abs(mu-s[0]/sites)>1.e-10) return -2;
        }
        if (i==steps) break;
        const int phase_index=i%per;
        const double L=levels[phase_index];
        if (!tau) T=temp(L,mu);
        if (i>=steps/2) {
            profile[3*phase_index]=L;
            profile[3*phase_index+1]+=mu;
            profile[3*phase_index+2]+=T;
        }
        const double offset=T+q*mu-opt;
        int idx=-1;
        // The running extrema enclose all occupied shades. The shortcut is
        // exact for zero weight but intentionally skips unused parent draws.
        const bool possible= offset-q*max_a<=1./std::sqrt(k) &&
                              offset-q*min_a>=-1./std::sqrt(k);
        if (possible) {
            for (int j=0;j<128;++j) {
                const int cand=parent.site();
                const double d=offset-q*a[cand];
                if (parent.u() < 1.-k*d*d) {idx=cand;break;}
            }
            if (idx<0) {
                ++fallback;
                double sum=0.;
                for (int j=0;j<sites;++j) {
                    const double d=offset-q*a[j];
                    sum+=std::max(0.,1.-k*d*d);
                    w[j]=sum;
                }
                if (sum>1.e-9) {
                    idx=std::upper_bound(w.begin(),w.end(),sum*parent.u())-w.begin();
                    if (idx==sites) return -3;
                }
            }
        }
        const int gone=death.site();
        const double change=.008*mut.normal();
        if (idx<0) {
            ++skipped;
            if (i>=steps/2) ++late;
        } else {
            const double child=std::clamp(a[idx]+change,0.,1.);
            mu+=(child-a[gone])/sites;
            a[gone]=child;
            min_a=std::min(min_a,child); max_a=std::max(max_a,child);
        }
        if (tau) T=factor*T+(1.-factor)*temp(L,mu);
    }
    for (int i=0;i<per;++i){
        profile[3*i+1]*=double(2*per)/steps;
        profile[3*i+2]*=double(2*per)/steps;
    }
    record[0]=skipped;record[1]=late;record[2]=fallback;
    return saved==count ? 0 : -4;
}

extern "C" int residual(double *a,int seed,double seasonal,double decadal,
                        double tau,double phase,int years,double *hist,
                        double *stats,double *profile,double *record) {
    return simulate_residual(a,seed,seasonal,decadal,tau,phase,years,hist,stats,
                             profile,record,0,nullptr,nullptr,nullptr);
}

extern "C" int residual_copies(double *a,int seed,double seasonal,double decadal,
                               double tau,double phase,int years,double *hist,
                               double *stats,double *profile,double *record,
                               int count,const int *ages,double *copies,int *missed) {
    return simulate_residual(a,seed,seasonal,decadal,tau,phase,years,hist,stats,
                             profile,record,count,ages,copies,missed);
}
