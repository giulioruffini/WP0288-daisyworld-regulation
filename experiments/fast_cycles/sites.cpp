// An independent finite, asynchronous test of the link between the two demographic laws.
#include "../dynamics/seasonal_events.cpp"
constexpr double mortality=.30, span=10.;
inline double level(double t,double peak) {
    return 1.26+peak*std::min(t/(28.*span),1.)*std::sin(2*pi*t/span);
}
extern "C" int reset_sites(int seed,double peak,double h,double future,double founder,
                           int years,double amplitude,int period,
                           double *trace,double *snap,double *info) {
    int n=int(std::lround(sites*(1.-mortality*(1.-h))));
    std::vector<double> a(sites,-1.),cdf(sites);
    for(int i=0;i<n;++i)a[i]=founder;
    double A=.5+double(n)/sites*(founder-.5);
    int low=n,miss=0,paired=0,empty=0,births=0;
    Stream arrival(7300000ULL+seed),index(7400000ULL+seed),
           select(7500000ULL+seed),mut(7600000ULL+seed);
    const double mean=1./((1.+mortality)*sites);
    double t=-mean*std::log(arrival.u());
    double maxA=founder,minA=founder;
    constexpr int pts=40;
    const int end=46*pts+years/period*pts;
    for(int j=0;j<=end;++j){
        const double next=j<=46*pts ? double(j)*span/pts :
            46*span+double(j-46*pts)*period/(3*pts);
        while(t<next && n>0){
            const double now=t;
            t-=mean*std::log(arrival.u());
            const int pos=index.site();
            const bool death=index.u()*(1.+mortality)<mortality;
            if(death!=(a[pos]>=0.)) continue;
            const double prev=death?a[pos]:.5;
            if(death && select.u()>=(now<46*span?h:future)){
                A+=(.5-prev)/sites; a[pos]=-1.;--n;low=std::min(n,low);++empty;
                continue;
            }
            const double input=now<46*span ? level(now,peak) :
                1.26+amplitude*std::sin(2*pi*(now-46*span)*3/period);
            const double b=temp(input,A)+q*A-opt;
            auto weight=[&](int i) {
                if(a[i]<0.)return 0.;
                const double d=b-q*a[i];
                return std::max(0.,1.-k*d*d);
            };
            int parent=-1;
            if(!death) {
                int i=index.site();
                if(select.u()>=weight(i)) continue;
                parent=i; ++births;
            } else {
                if(b-q*maxA<=1./std::sqrt(k) && b-q*minA>=-1./std::sqrt(k)){
                    for(int trial=0;trial<64;++trial) {
                        int i=select.site();
                        if(select.u()<weight(i)){parent=i;break;}
                    }
                    if(parent<0) {
                        double total=0.; minA=1.;maxA=0.;
                        for(int i=0;i<sites;++i){
                            if(a[i]>=0.){minA=std::min(minA,a[i]);maxA=std::max(maxA,a[i]);}
                            total+=weight(i);cdf[i]=total;
                        }
                        if(total>1.e-9){
                            parent=std::upper_bound(cdf.begin(),cdf.end(),total*select.u())-cdf.begin();
                            if(parent>=sites)return -3;
                        }
                    }
                }
                if(parent<0){++miss;continue;}
                ++paired;
            }
            const double child=std::clamp(a[parent]+.008*mut.normal(),0.,1.);
            A+=(child-prev)/sites;
            a[pos]=child;
            if(!death)++n;
            minA=std::min(minA,child);maxA=std::max(maxA,child);
        }
        trace[2*j]=double(n)/sites;trace[2*j+1]=A;
        if(j==46*pts && years>0){
            info[5]=miss; info[6]=low;
            low=n;miss=0;paired=0;
        }
        if(j>=end-pts) std::copy(a.begin(),a.end(),snap+(j-end+pts)*sites);
    }
    double check=0.;
    for(auto x:a)check+=x<0.?.5:x;
    if(std::abs(check/sites-A)>1.e-10)return -1;
    if(int(std::lround(sites*(1.-mortality*(1.-h))))+births-empty!=n)return -2;
    info[0]=low;info[1]=miss;info[2]=paired;info[3]=empty;info[4]=births;
    return n;
}

extern "C" int continue_sites(int seed,double peak,double h,double founder,
                              int years,double amplitude,int period,
                              double *trace,double *snap,double *info) {
    return reset_sites(seed,peak,h,h,founder,years,amplitude,period,trace,snap,info);
}

extern "C" int population(int seed,double peak,double h,double founder,
                           double *trace,double *snap,double *info) {
    return continue_sites(seed,peak,h,founder,0,0.,1,trace,snap,info);
}
