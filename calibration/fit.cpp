// Arclume Windows proposal ranker. Offline CPU fit, no model or accelerator required.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
using namespace std;

constexpr int P=32,Classes=17,Groups=6;
using Row=array<double,P>;
using Square=array<Row,P>;
using Model=array<Row,Groups>;
constexpr Row prior={.8,.8,0.,0.,0.,1.,.8,0.};
struct Ex {
    int cell,fold,label;
    Row f[Classes]{};
};
double dot(const Row& w,const Row& f){
    return inner_product(w.begin(),w.end(),f.begin(),0.);
}
// Strictly convex regularized negative log likelihood, using double precision
// for the fit. The initial coefficients are a softened draft-model prior.
double cost(const vector<const Ex*>& t,const Row&w,Row*grad=nullptr,Square*hess=nullptr) {
    double result=0.;
    if(grad)*grad=Row{};
    if(hess)*hess=Square{};
    for(int i=0;i<P;i++){
        double regularity=i<2?90.:(i==2?60.:28.);
        double a=w[i]-prior[i];
        result+=.5*regularity*a*a;
        if(grad)(*grad)[i]=regularity*a;
        if(hess)(*hess)[i][i]=regularity;
    }
    for(auto e:t){
        double logits[Classes],mx=-numeric_limits<double>::infinity();
        for(int j=0;j<Classes;j++){logits[j]=dot(w,e->f[j]);mx=max(mx,logits[j]);}
        result+=mx-logits[e->label];
        double sum=0.;
        for(double& x:logits){x=exp(x-mx);sum+=x;}
        result+=log(sum);
        if(!grad)continue;
        Row mean{};
        for(int j=0;j<Classes;j++){
            const double prob=logits[j]/sum;
            const auto& x=e->f[j];
            for(int i=0;i<P;i++){
                double v=prob*x[i];mean[i]+=v;
                for(int k=0;k<=i;k++)(*hess)[i][k]+=v*x[k];
            }
        }
        for(int i=0;i<P;i++){
            (*grad)[i]+=mean[i]-e->f[e->label][i];
            for(int k=0;k<=i;k++)(*hess)[i][k]-=mean[i]*mean[k];
        }
    }
    if(!isfinite(result))throw runtime_error("fit objective non-finite");
    return result;
}
Row solve(Square a,Row x) {
    // Cholesky solve of a positive-definite Hessian with a ridge term.
    for(int i=0;i<P;i++){
        for(int j=0;j<=i;j++) {
            for(int k=0;k<j;k++)a[i][j]-=a[i][k]*a[j][k];
            if(i==j){
                if(!(a[i][i]>0))throw runtime_error("hessian not positive definite");
                a[i][i]=sqrt(a[i][i]);
            }else a[i][j]/=a[j][j];
        }
        for(int k=0;k<i;k++)x[i]-=a[i][k]*x[k];
        x[i]/=a[i][i];
    }
    for(int i=P-1;i>=0;i--){
        for(int k=i+1;k<P;k++)x[i]-=a[k][i]*x[k];
        x[i]/=a[i][i];
    }
    return x;
}
Model estimate(const vector<Ex>&rows,int skip){
    Model ret;
    for(int k=0;k<Groups;k++){
        vector<const Ex*> t;
        for(auto& e:rows)if(e.cell==k&&e.fold!=skip)t.push_back(&e);
        if(t.size()<120)throw runtime_error("small calibration cell");
        Row w=prior;double start=cost(t,w);
        for(int j=0;j<20;j++) {
            Row g;Square h;
            double y=cost(t,w,&g,&h);Row delta=solve(h,g);double scale=1.;
            if(dot(delta,g)<1e-7)break;
            Row next{};
            for(;;){
                for(int i=0;i<P;i++)next[i]=w[i]-scale*delta[i];
                if(cost(t,next)<=y-scale*dot(delta,g)*.0001)break;
                if((scale*=.5)<1e-9)throw runtime_error("line search failed");
            }
            w=next;
        }
        ret[k]=w;
        double end=cost(t,w);
        if(end>start+1e-6||any_of(w.begin(),w.end(),[](double v){return !isfinite(v)||abs(v)>12.;}))
            throw runtime_error("poorly conditioned calibration");
        fprintf(stderr,"skip=%d cell=%d n=%zu penalized_nll=%.6f->%.6f\n",
                skip,k,t.size(),start/t.size(),end/t.size());
    }
    return ret;
}


// Little-endian records: cell, fold, label (3 bytes), then 17 rows x 32 binary64s.
int main(int argc, char** argv) try {
    if (argc != 2) throw runtime_error("usage: fit u72.bin");
    ifstream input(argv[1], ios::binary);
    if (!input) throw runtime_error("cannot open feature file");
    vector<Ex> rows;
    rows.reserve(36668);
    for (int i = 0; i < 36668; ++i) {
        auto& e = rows.emplace_back();
        e.cell = input.get();
        e.fold = input.get();
        e.label = input.get();
        if (e.cell < 0 || e.cell >= Groups || e.fold < 0 || e.fold > 2 ||
            e.label < 0 || e.label >= Classes) throw runtime_error("invalid label");
        for (auto& row : e.f) {
            if (!input.read(reinterpret_cast<char*>(row.data()), P * sizeof(double)))
                throw runtime_error("truncated feature matrix");
            for (double v : row) if (!isfinite(v)) throw runtime_error("non-finite value");
        }
    }
    if (input.peek() != EOF) throw runtime_error("unexpected extra rows");
    auto model = estimate(rows, -1);
    cout << setprecision(12) << "[";
    for (int k = 0; k < Groups; ++k) {
        cout << (k ? ", [" : "[");
        for (int j = 0; j < P; ++j) cout << (j ? ", " : "") << model[k][j];
        cout << "]";
    }
    cout << "]" << endl;
    return 0;
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
