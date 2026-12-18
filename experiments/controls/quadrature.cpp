// Integrate individual growth over an update, holding its mean albedo fixed.
#include "../dynamics/seasonal_events.cpp"

extern "C" void integrate_weights(const double* albedos, double A, int n,
                                 const double* levels, const double* weights,
                                 double* result) {
    std::fill(result, result+sites, 0.);
    for(int j=0;j<n;++j) {
        const double T = temp(levels[j],A);
        for(int i=0;i<sites;++i) {
            const double d=T+q*(A-albedos[i])-opt;
            result[i]+=weights[j]*std::max(0.,1.-k*d*d);
        }
    }
}
