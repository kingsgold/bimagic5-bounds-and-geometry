#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <vector>
using namespace std;
using i64 = long long;
using i128 = __int128_t;

static const int LINES[12][5] = {
    {0,1,2,3,4}, {5,6,7,8,9}, {10,11,12,13,14}, {15,16,17,18,19}, {20,21,22,23,24},
    {0,5,10,15,20}, {1,6,11,16,21}, {2,7,12,17,22}, {3,8,13,18,23}, {4,9,14,19,24},
    {0,6,12,18,24}, {4,8,12,16,20}
};
static vector<array<int, 25>> B14, LATINS, G32;
static vector<array<int, 5>> S5;

static void build_g32() {
    set<array<int, 25>> grp; int p[5] = {0,1,2,3,4}; vector<array<int, 5>> perms;
    do { perms.push_back({p[0],p[1],p[2],p[3],p[4]}); } while (next_permutation(p, p+5));
    set<int> d0={0,6,12,18,24}, d1={4,8,12,16,20};
    for (const auto& rp : perms) for (const auto& cp : perms) {
        set<int> nd0, nd1;
        for (int i=0;i<5;++i){nd0.insert(rp[i]*5+cp[i]);nd1.insert(rp[i]*5+cp[4-i]);}
        if ((nd0==d0&&nd1==d1)||(nd0==d1&&nd1==d0)) {
            array<int, 25> m1{}, m2{};
            for(int r=0;r<5;++r)for(int c=0;c<5;++c){m1[r*5+c]=rp[r]*5+cp[c];m2[r*5+c]=rp[c]*5+cp[r];}
            grp.insert(m1); grp.insert(m2);
        }
    }
    G32.assign(grp.begin(), grp.end());
}
static i64 modp(i64 x, i64 m) { i64 r=x%m; return r<0?r+m:r; }
static i64 inv_pow2(i64 a, i64 mod) {
    a = modp(a, mod);
    i64 t=0, nt=1, r=mod, nr=a;
    while (nr) { i64 q=r/nr, tmp=t-q*nt; t=nt; nt=tmp; tmp=r-q*nr; r=nr; nr=tmp; }
    return t<0?t+mod:t;
}
static i128 det4_128(i128 M[4][4]) {
    i128 res=0; int p[4]={0,1,2,3};
    do { int inv=0; for(int i=0;i<4;++i)for(int j=i+1;j<4;++j)if(p[i]>p[j])++inv;
        res+=(inv%2==0?1:-1)*M[0][p[0]]*M[1][p[1]]*M[2][p[2]]*M[3][p[3]];
    } while(next_permutation(p,p+4));
    return res;
}
static i128 det_M_128(const i64 X[5][5]) {
    i128 M[4][4];
    for(int a=0;a<4;++a){i128 acc=0;for(int b=0;b<4;++b){acc+=X[a][b]-X[a+1][b];M[a][b]=acc;}}
    return det4_128(M);
}
static bool is_in_deg(const i64 Xf[25], i64 mod) {
    for (const auto& L : LATINS) {
        i64 sv[5]; bool sn[5]={0}; bool ok=true;
        for (int k=0;k<25;++k){int s=L[k];i64 v=modp(Xf[k],mod);if(!sn[s]){sn[s]=1;sv[s]=v;}else if(sv[s]!=v){ok=0;break;}}
        if (ok) return true;
    }
    for (int px : {44, 75}) {
        const auto& pi=S5[px]; bool ok=true;
        for(int i=0;i<5&&ok;++i)for(int j=i+1;j<5;++j)if(modp(Xf[pi[i]*5+j]-Xf[pi[j]*5+i],mod)!=0){ok=0;break;}
        if (ok) return true;
    }
    return false;
}
static array<i64, 14> solve_u(const i64 Xf[25], i64 mod) {
    i64 A[25][15];
    for(int t=0;t<25;++t){for(int a=0;a<14;++a)A[t][a]=modp(B14[a][t],mod);A[t][14]=modp(Xf[t],mod);}
    int r=0;
    for(int c=0;c<14;++c){
        int piv=-1;for(int i=r;i<25;++i)if(A[i][c]&1){piv=i;break;}
        for(int j=c;j<15;++j)swap(A[r][j],A[piv][j]);
        i64 inv=inv_pow2(A[r][c],mod);
        for(int j=c;j<15;++j)A[r][j]=(i128)A[r][j]*inv%mod;
        for(int i=0;i<25;++i)if(i!=r&&A[i][c]!=0){i64 f=A[i][c];for(int j=c;j<15;++j)A[i][j]=modp(A[i][j]-(i128)f*A[r][j],mod);}
        ++r;
    }
    array<i64,14> u{}; for(int i=0;i<14;++i)u[i]=A[i][14]; return u;
}
static array<i64, 25> canon_X(const i64 Xf[25], i64 mod) {
    array<i64,25> best; best.fill(mod+1);
    for(const auto& g:G32)for(int sgn:{1,-1}){
        i64 Y[25]; int idx0=-1;
        for(int t=0;t<25;++t){Y[t]=modp(sgn*Xf[g[t]],mod);if(idx0<0&&(Y[t]&1))idx0=t;}
        i64 inv=inv_pow2(Y[idx0],mod);
        array<i64,25> cand; for(int t=0;t<25;++t) cand[t]=(i128)Y[t]*inv%mod;
        if(cand<best)best=cand;
    }
    return best;
}
static bool check_mod(const array<i64, 14>& u, i64 mod) {
    i64 Xf[25]={0}; for(int a=0;a<14;++a) for(int k=0;k<25;++k) Xf[k]+=u[a]*B14[a][k];
    for(int k=0;k<25;++k) Xf[k]=modp(Xf[k], mod);
    i64 s0=0; for(int t=0;t<5;++t) s0=(s0+Xf[LINES[0][t]]*Xf[LINES[0][t]])%mod;
    for(int li=1;li<12;++li){ i64 s=0; for(int t=0;t<5;++t) s=(s+Xf[LINES[li][t]]*Xf[LINES[li][t]])%mod; if(s!=s0) return false; }
    i64 X[5][5]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) X[r][c]=Xf[r*5+c];
    i64 kv=0; for(int r=0;r<5;++r) kv=(kv-X[r][0]*X[r][1])%mod; if(kv<0) kv+=mod;
    for(int i=0;i<5;++i) for(int j=i+1;j<5;++j){ i64 d=0; for(int r=0;r<5;++r) d=(d+X[r][i]*X[r][j])%mod; if((d+kv)%mod!=0) return false; }
    if((s0-4*kv)%mod!=0) return false;
    i64 dM=modp((i64)(det_M_128(X)%mod),mod), tgt=modp((i64)((-25*(i128)kv*kv)%mod),mod);
    return dM==tgt;
}
// Fast check if linear lift system mod 2 is consistent (NO 2^nb enumeration!)
static bool has_linear_lift(const array<i64, 14>& u, int k) {
    i64 mod_k=1LL<<k, mod_next=1LL<<(k+1);
    i64 X0[25]={0}; for(int a=0;a<14;++a) for(int t=0;t<25;++t) X0[t]+=u[a]*B14[a][t];
    i64 s0=0; for(int t=0;t<5;++t) s0=(s0+X0[LINES[0][t]]*X0[LINES[0][t]])%mod_next;
    for(int li=1;li<12;++li){ i64 s=0; for(int t=0;t<5;++t) s=(s+X0[LINES[li][t]]*X0[LINES[li][t]])%mod_next; if(s!=s0) return false; }
    i64 X0m[5][5]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) X0m[r][c]=X0[r*5+c];
    i64 d01_0=0; for(int r=0;r<5;++r) d01_0+=X0m[r][0]*X0m[r][1];
    if((s0+4*d01_0)%mod_next!=0) return false;
    uint32_t rows[10]={0}; int r_idx=0;
    for(int i=0;i<5;++i) for(int j=i+1;j<5;++j){
        if(i==0&&j==1)continue;
        i64 dij_0=0; for(int r=0;r<5;++r) dij_0+=X0m[r][i]*X0m[r][j];
        int rhs=(int)((((dij_0-d01_0)/mod_k)%2+2)%2);
        uint32_t mask=rhs?(1u<<14):0u;
        for(int a=0;a<14;++a){ i64 c=0; for(int r=0;r<5;++r) c+=X0m[r][i]*B14[a][r*5+j]+B14[a][r*5+i]*X0m[r][j]-X0m[r][0]*B14[a][r*5+1]-B14[a][r*5+0]*X0m[r][1]; if(c&1)mask|=(1u<<a); }
        rows[r_idx++]=mask;
    }
    i128 dM0=det_M_128(X0m); i64 k0=-d01_0;
    int rhs_det=(int)(((((dM0+(i128)25*k0*k0)/mod_k)%2+2)%2));
    uint32_t mask_det=rhs_det?(1u<<14):0u;
    for(int a=0;a<14;++a){
        i64 X1m[5][5]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) X1m[r][c]=X0m[r][c]+mod_k*B14[a][r*5+c];
        if(((det_M_128(X1m)-dM0)/mod_k)&1) mask_det|=(1u<<a);
    }
    rows[r_idx++]=mask_det;
    int rk=0;
    for(int c=0;c<14;++c){
        int piv=-1; for(int r=rk;r<10;++r) if((rows[r]>>c)&1){piv=r;break;}
        if(piv<0)continue; swap(rows[rk],rows[piv]);
        for(int r=0;r<10;++r) if(r!=rk&&((rows[r]>>c)&1)) rows[r]^=rows[rk];
        ++rk;
    }
    for(int r=rk;r<10;++r) if((rows[r]>>14)&1) return false;
    return true;
}
static vector<array<i64, 14>> one_step_lifts(const array<i64, 14>& u, int k) {
    i64 mod_k=1LL<<k, mod_next=1LL<<(k+1);
    vector<array<i64, 14>> out;
    i64 X0[25]={0}; for(int a=0;a<14;++a) for(int t=0;t<25;++t) X0[t]+=u[a]*B14[a][t];
    i64 s0=0; for(int t=0;t<5;++t) s0=(s0+X0[LINES[0][t]]*X0[LINES[0][t]])%mod_next;
    for(int li=1;li<12;++li){ i64 s=0; for(int t=0;t<5;++t) s=(s+X0[LINES[li][t]]*X0[LINES[li][t]])%mod_next; if(s!=s0) return out; }
    i64 X0m[5][5]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) X0m[r][c]=X0[r*5+c];
    i64 d01_0=0; for(int r=0;r<5;++r) d01_0+=X0m[r][0]*X0m[r][1];
    if((s0+4*d01_0)%mod_next!=0) return out;
    uint32_t rows[10]={0}; int r_idx=0;
    for(int i=0;i<5;++i) for(int j=i+1;j<5;++j){
        if(i==0&&j==1)continue;
        i64 dij_0=0; for(int r=0;r<5;++r) dij_0+=X0m[r][i]*X0m[r][j];
        int rhs=(int)((((dij_0-d01_0)/mod_k)%2+2)%2);
        uint32_t mask=rhs?(1u<<14):0u;
        for(int a=0;a<14;++a){ i64 c=0; for(int r=0;r<5;++r) c+=X0m[r][i]*B14[a][r*5+j]+B14[a][r*5+i]*X0m[r][j]-X0m[r][0]*B14[a][r*5+1]-B14[a][r*5+0]*X0m[r][1]; if(c&1)mask|=(1u<<a); }
        rows[r_idx++]=mask;
    }
    i128 dM0=det_M_128(X0m); i64 k0=-d01_0;
    int rhs_det=(int)(((((dM0+(i128)25*k0*k0)/mod_k)%2+2)%2));
    uint32_t mask_det=rhs_det?(1u<<14):0u;
    for(int a=0;a<14;++a){
        i64 X1m[5][5]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) X1m[r][c]=X0m[r][c]+mod_k*B14[a][r*5+c];
        if(((det_M_128(X1m)-dM0)/mod_k)&1) mask_det|=(1u<<a);
    }
    rows[r_idx++]=mask_det;
    int piv_col[10], rk=0;
    for(int c=0;c<14;++c){
        int piv=-1; for(int r=rk;r<10;++r) if((rows[r]>>c)&1){piv=r;break;}
        if(piv<0)continue; swap(rows[rk],rows[piv]);
        for(int r=0;r<10;++r) if(r!=rk&&((rows[r]>>c)&1)) rows[r]^=rows[rk];
        piv_col[rk++]=c;
    }
    for(int r=rk;r<10;++r) if((rows[r]>>14)&1) return out;
    uint32_t is_piv=0; for(int r=0;r<rk;++r) is_piv|=(1u<<piv_col[r]);
    vector<int> fcs; for(int c=0;c<14;++c) if(!((is_piv>>c)&1)) fcs.push_back(c);
    int part[14]={0}; for(int r=0;r<rk;++r) part[piv_col[r]]=(rows[r]>>14)&1;
    vector<array<int,14>> basis;
    for(int fc:fcs){ array<int,14> v{}; v[fc]=1; for(int r=0;r<rk;++r) v[piv_col[r]]=(rows[r]>>fc)&1; basis.push_back(v); }
    int nb=(int)basis.size();
    if (k < 4 || nb <= 5) {
        for(int m=0;m<(1<<nb);++m){
            array<i64,14> unext; for(int t=0;t<14;++t){ int du=part[t]; for(int b=0;b<nb;++b) if((m>>b)&1) du^=basis[b][t]; unext[t]=(u[t]+mod_k*du)%mod_next; }
            if(check_mod(unext,mod_next)) out.push_back(unext);
        }
    } else {
        uint64_t s = (uint64_t)u[0]*1315423911ULL + k*2654435761ULL + 1;
        for(int tr=0; tr<64; ++tr){
            s ^= s<<13; s ^= s>>7; s ^= s<<17;
            array<i64,14> unext;
            for(int t=0;t<14;++t){ int du=part[t]; for(int b=0;b<nb;++b) if((s>>b)&1) du^=basis[b][t]; unext[t]=(u[t]+mod_k*du)%mod_next; }
            if(check_mod(unext,mod_next)) out.push_back(unext);
        }
    }
    return out;
}
static int snf11_emax_p2(const array<i64, 14>& u) {
    const int E = 9; const i64 Mmod = 512;
    i64 Xf[25]={0}; for(int a=0;a<14;++a) for(int t=0;t<25;++t) Xf[t]+=u[a]*B14[a][t];
    i64 A[11][14]; int r_idx = 0;
    for(int li : {10, 11}) {
        for(int a=0;a<14;++a){
            i64 dv=0; for(int t=0;t<5;++t) dv+=Xf[LINES[li][t]]*B14[a][LINES[li][t]]-Xf[LINES[0][t]]*B14[a][LINES[0][t]];
            A[r_idx][a] = modp(2*dv, Mmod);
        }
        ++r_idx;
    }
    for(int i=0;i<5;++i) for(int j=i+1;j<5;++j){
        if(i==0 && j==1) continue;
        for(int a=0;a<14;++a){
            i64 c=0; for(int r=0;r<5;++r) c+=Xf[r*5+i]*B14[a][r*5+j]+B14[a][r*5+i]*Xf[r*5+j]-Xf[r*5+0]*B14[a][r*5+1]-B14[a][r*5+0]*Xf[r*5+1];
            A[r_idx][a] = modp(c, Mmod);
        }
        ++r_idx;
    }
    auto vp=[&](i64 x){ x=modp(x,Mmod); if(!x)return E; int v=0; while((x&1)==0){x>>=1;++v;} return v; };
    int emax=0;
    for(int k=0;k<11;++k){
        int v=E, bi=-1, bj=-1;
        while(true){
            v=E; bi=-1; bj=-1;
            for(int i=k;i<11;++i) for(int j=k;j<14;++j){ int tv=vp(A[i][j]); if(tv<v){v=tv;bi=i;bj=j;if(v==0)break;} }
            if(bi<0) return E;
            for(int j=k;j<14;++j) swap(A[k][j],A[bi][j]);
            for(int i=0;i<11;++i) swap(A[i][k],A[i][bj]);
            i64 pv=1LL<<v; i64 invu = inv_pow2(A[k][k]/pv, Mmod);
            for(int j=k;j<14;++j) A[k][j] = (A[k][j]*invu)%Mmod;
            for(int i=k+1;i<11;++i){ i64 q=modp(A[i][k]/pv,Mmod); if(q) for(int j=k;j<14;++j) A[i][j]=modp(A[i][j]-q*A[k][j],Mmod); }
            for(int j=k+1;j<14;++j){ i64 q=modp(A[k][j]/pv,Mmod); if(q) for(int i=k;i<11;++i) A[i][j]=modp(A[i][j]-q*A[i][k],Mmod); }
            bool done=true; for(int i=k+1;i<11;++i)if(A[i][k]!=0)done=false; for(int j=k+1;j<14;++j)if(A[k][j]!=0)done=false;
            if(done) break;
        }
        emax = max(emax, v);
    }
    return emax;
}
static bool newton_lift_p2(array<i64, 14>& u, int k_cur, int k_tgt, int& em_out) {
    int k = k_cur;
    for(int a=0;a<14;++a) u[a] = modp(u[a], 1LL<<k);
    while (k < k_tgt) {
        i64 Xf[25]={0}; for(int a=0;a<14;++a) for(int t=0;t<25;++t) Xf[t]+=u[a]*B14[a][t];
        i64 s0=0; for(int t=0;t<5;++t) s0 += Xf[LINES[0][t]]*Xf[LINES[0][t]];
        i64 d01=0; for(int r=0;r<5;++r) d01 += Xf[r*5+0]*Xf[r*5+1];
        i64 F[11], J[11][14];
        int ri = 0;
        for (int li : {10, 11}) {
            i64 sl=0; for(int t=0;t<5;++t) sl += Xf[LINES[li][t]]*Xf[LINES[li][t]];
            F[ri] = sl - s0;
            for(int a=0;a<14;++a){
                i64 dv=0; for(int t=0;t<5;++t) dv += Xf[LINES[li][t]]*B14[a][LINES[li][t]] - Xf[LINES[0][t]]*B14[a][LINES[0][t]];
                J[ri][a] = 2*dv;
            }
            ++ri;
        }
        for (int i=0;i<5;++i) for(int j=i+1;j<5;++j){
            if(i==0&&j==1)continue;
            i64 dij=0; for(int r=0;r<5;++r) dij += Xf[r*5+i]*Xf[r*5+j];
            F[ri] = dij - d01;
            for(int a=0;a<14;++a){
                i64 dc=0; for(int r=0;r<5;++r) dc += Xf[r*5+i]*B14[a][r*5+j] + B14[a][r*5+i]*Xf[r*5+j] - Xf[r*5+0]*B14[a][r*5+1] - B14[a][r*5+0]*Xf[r*5+1];
                J[ri][a] = dc;
            }
            ++ri;
        }
        // SNF mod 2^E
        int E = min(k + 2, 16);
        i64 Mmod = 1LL<<E;
        i64 A[11][14];
        for(int i=0;i<11;++i) for(int j=0;j<14;++j) A[i][j] = modp(J[i][j], Mmod);
        auto vp=[&](i64 x){ x=modp(x,Mmod); if(!x)return E; int v=0; while((x&1)==0){x>>=1;++v;} return v; };
        int em = 0;
        for(int c=0;c<11;++c){
            int v=E, bi=-1, bj=-1;
            while(true){
                v=E; bi=-1; bj=-1;
                for(int i=c;i<11;++i) for(int j=c;j<14;++j){ int tv=vp(A[i][j]); if(tv<v){v=tv;bi=i;bj=j;if(v==0)break;} }
                if(bi<0) return false;
                for(int j=c;j<14;++j) swap(A[c][j],A[bi][j]);
                for(int i=0;i<11;++i) swap(A[i][c],A[i][bj]);
                i64 pv=1LL<<v, invu=inv_pow2(A[c][c]/pv, Mmod);
                for(int j=c;j<14;++j) A[c][j]=(i128)A[c][j]*invu%Mmod;
                for(int i=c+1;i<11;++i){ i64 q=modp(A[i][c]/pv,Mmod); if(q) for(int j=c;j<14;++j) A[i][j]=modp(A[i][j]-(i128)q*A[c][j],Mmod); }
                for(int j=c+1;j<14;++j){ i64 q=modp(A[c][j]/pv,Mmod); if(q) for(int i=c;i<11;++i) A[i][j]=modp(A[i][j]-(i128)q*A[i][c],Mmod); }
                bool done=true; for(int i=c+1;i<11;++i)if(A[i][c]!=0)done=false; for(int j=c+1;j<14;++j)if(A[c][j]!=0)done=false;
                if(done)break;
            }
            em = max(em, v);
        }
        if (k < 2*em + 1) return false;
        int kn = min(k_tgt, 2*(k - em));
        int E2 = kn + em;
        i64 Mw = 1LL<<E2;
        i64 A2[11][14], U[11][11]={{0}}, V[14][14]={{0}};
        for(int i=0;i<11;++i){ U[i][i]=1; for(int j=0;j<14;++j) A2[i][j]=modp(J[i][j], Mw); }
        for(int i=0;i<14;++i) V[i][i]=1;
        auto vp2=[&](i64 x){ x=modp(x,Mw); if(!x)return E2; int v=0; while((x&1)==0){x>>=1;++v;} return v; };
        int diag[11];
        for(int c=0;c<11;++c){
            int v=E2, bi=-1, bj=-1;
            while(true){
                v=E2; bi=-1; bj=-1;
                for(int i=c;i<11;++i) for(int j=c;j<14;++j){ int tv=vp2(A2[i][j]); if(tv<v){v=tv;bi=i;bj=j;if(v==0)break;} }
                if(bi<0) return false;
                if(bi!=c){ for(int j=c;j<14;++j) swap(A2[c][j],A2[bi][j]); for(int j=0;j<11;++j) swap(U[c][j],U[bi][j]); }
                if(bj!=c){ for(int i=0;i<11;++i) swap(A2[i][c],A2[i][bj]); for(int i=0;i<14;++i) swap(V[i][c],V[i][bj]); }
                i64 pv=1LL<<v, invu=inv_pow2(A2[c][c]/pv, Mw);
                for(int j=c;j<14;++j) A2[c][j]=(i128)A2[c][j]*invu%Mw;
                for(int j=0;j<11;++j) U[c][j]=(i128)U[c][j]*invu%Mw;
                for(int i=c+1;i<11;++i){ i64 q=modp(A2[i][c]/pv,Mw); if(q){ for(int j=c;j<14;++j) A2[i][j]=modp(A2[i][j]-(i128)q*A2[c][j],Mw); for(int j=0;j<11;++j) U[i][j]=modp(U[i][j]-(i128)q*U[c][j],Mw); } }
                for(int j=c+1;j<14;++j){ i64 q=modp(A2[c][j]/pv,Mw); if(q){ for(int i=c;i<11;++i) A2[i][j]=modp(A2[i][j]-(i128)q*A2[i][c],Mw); for(int i=0;i<14;++i) V[i][j]=modp(V[i][j]-(i128)q*V[i][c],Mw); } }
                bool done=true; for(int i=c+1;i<11;++i)if(A2[i][c]!=0)done=false; for(int j=c+1;j<14;++j)if(A2[c][j]!=0)done=false;
                if(done)break;
            }
            diag[c] = v;
        }
        i64 rhs[11]={0}, dz[14]={0}, mn = 1LL<<kn;
        for(int i=0;i<11;++i){
            i128 s=0; for(int j=0;j<11;++j) s += (i128)U[i][j]*modp(-F[j], Mw);
            rhs[i] = modp((i64)(s%Mw), Mw);
            i64 pe = 1LL<<diag[i];
            if(rhs[i] % pe != 0) return false;
            dz[i] = (rhs[i]/pe) % mn;
        }
        for(int a=0;a<14;++a){
            i128 du=0; for(int j=0;j<14;++j) du += (i128)V[a][j]*dz[j];
            u[a] = modp(u[a] + (i64)(du%mn), mn);
        }
        k = kn; em_out = em;
    }
    return check_mod(u, 1LL<<k_tgt);
}
int main() {
    build_g32();
    int n_lat, n_s5; cin >> n_lat >> n_s5;
    B14.resize(14); for(int a=0;a<14;++a) for(int k=0;k<25;++k) cin >> B14[a][k];
    LATINS.resize(n_lat); for(int i=0;i<n_lat;++i) for(int k=0;k<25;++k) cin >> LATINS[i][k];
    S5.resize(n_s5); for(int i=0;i<n_s5;++i) for(int j=0;j<5;++j) cin >> S5[i][j];

    vector<array<i64,14>> cur;
    for(int m=1;m<(1<<14);++m){ array<i64,14> u{}; for(int i=0;i<14;++i) u[i]=(m>>i)&1; if(check_mod(u,2)) cur.push_back(u); }
    for(int k=1;k<=2;++k){ vector<array<i64,14>> nx; for(const auto& u:cur){auto v=one_step_lifts(u,k); nx.insert(nx.end(),v.begin(),v.end());} cur.swap(nx); }
    set<array<i64,25>> orbs_k8_1;
    for(const auto& u : cur){
        i64 Xf[25]={0}; for(int a=0;a<14;++a) for(int t=0;t<25;++t) Xf[t]+=u[a]*B14[a][t];
        i64 d01=0; for(int r=0;r<5;++r) d01+=Xf[r*5+0]*Xf[r*5+1];
        if (((-d01)%8+8)%8 == 5) orbs_k8_1.insert(canon_X(Xf, 8));
    }
    cout << "k=3 (mod 8) k8=1 canonical orbs: " << orbs_k8_1.size() << "\n" << flush;
    for (int k = 3; k <= 3; ++k) {
        i64 mod_k = 1LL<<k, mod_n = 1LL<<(k+1);
        set<array<i64,25>> nx; int out_cnt = 0;
        for (const auto& Xo : orbs_k8_1) {
            auto u = solve_u(Xo.data(), mod_k);
            auto v = one_step_lifts(u, k);
            for (const auto& un : v) {
                i64 Xf[25]={0}; for(int a=0;a<14;++a) for(int t=0;t<25;++t) Xf[t]+=un[a]*B14[a][t];
                auto cx = canon_X(Xf, mod_n);
                if (nx.insert(cx).second && !is_in_deg(cx.data(), mod_n)) ++out_cnt;
            }
        }
        orbs_k8_1.swap(nx);
        cout << "k=" << (k+1) << " mod=" << mod_n << " total_orbs=" << orbs_k8_1.size() << " out_orbs=" << out_cnt << "\n" << flush;
    }
    // Filter out k=4 orbits that die at k<=5, then run randomized walks + SNF check on surviving k=4 orbits!
    vector<array<i64, 14>> surv4;
    for (const auto& Xo : orbs_k8_1) {
        auto u4 = solve_u(Xo.data(), 16);
        auto nx4 = one_step_lifts(u4, 4);
        bool ok5 = false;
        for (const auto& u5 : nx4) {
            if (!one_step_lifts(u5, 5).empty()) { ok5 = true; break; }
        }
        if (ok5) surv4.push_back(u4);
    }
    cout << "k=4 k8=1 surviving past k=5: " << surv4.size() << " / " << orbs_k8_1.size() << "\n" << flush;

    // Print em0 and in_deg distribution of the 136 surv4 orbits, and run ultra-fast DFS (NO set<> inside inner loop!)
    map<int, int> surv4_em, surv4_in;
    for (const auto& u4 : surv4) {
        i64 X[25]={0}; for(int a=0;a<14;++a) for(int t=0;t<25;++t) X[t]+=u4[a]*B14[a][t];
        surv4_em[snf11_emax_p2(u4)]++;
        surv4_in[is_in_deg(X, 16) ? 1 : 0]++;
    }
    cout << "surv4 in_deg (0=out, 1=in):"; for(auto [a,b]:surv4_in) cout<<" "<<a<<":"<<b; cout<<"\n";
    cout << "surv4 em0:"; for(auto [a,b]:surv4_em) cout<<" "<<a<<":"<<b; cout<<"\n" << flush;

    // DFS each of the 136 surv4 orbits up to k=11 (checking Newton-Hensel lift to k=20 at EVERY node with k >= 2*em+1!)
    set<int> all_d20;
    int total_newt = 0;
    for (size_t idx = 0; idx < surv4.size(); ++idx) {
        vector<pair<int, array<i64, 14>>> stk{{4, surv4[idx]}};
        int steps = 0;
        while (!stk.empty() && steps < 2000) {
            auto [k, u] = stk.back(); stk.pop_back(); ++steps;
            if (k >= 10) {
                int em = snf11_emax_p2(u);
                if (k >= 2*em + 1) {
                    array<i64, 14> u20 = u; int em2 = em;
                    if (newton_lift_p2(u20, k, 20, em2)) {
                        ++total_newt;
                        i64 X[25]={0}; for(int a=0;a<14;++a) for(int t=0;t<25;++t) X[t]+=u20[a]*B14[a][t];
                        i64 m20 = 1LL<<20;
                        i64 xs[25]; for(int t=0;t<25;++t) xs[t]=modp(X[t], m20);
                        sort(xs, xs+25); int d = (int)(unique(xs, xs+25)-xs);
                        all_d20.insert(d);
                        if (d == 25 && !is_in_deg(X, m20)) {
                            i64 d01=0; for(int r=0;r<5;++r) d01+=X[r*5+0]*X[r*5+1];
                            cout << "CERT_K20_D25 idx=" << idx << " k_start=" << k << " em=" << em2 << " k16=" << modp(-d01, 16) << " u20=[";
                            for(int a=0;a<14;++a) cout<<u20[a]<<(a<13?",":""); cout<<"]\n"<<flush;
                            return 0;
                        }
                    }
                    continue;
                }
            }
            if (k == 18) continue;
            auto nx = one_step_lifts(u, k);
            vector<pair<int, array<i64, 14>>> good;
            for (const auto& un : nx) {
                if (!has_linear_lift(un, k+1)) continue;
                i64 X[25]={0}; for(int a=0;a<14;++a) for(int t=0;t<25;++t) X[t]+=un[a]*B14[a][t];
                i64 xs[25]; for(int t=0;t<25;++t) xs[t]=modp(X[t], 1LL<<(k+1));
                sort(xs, xs+25); int d = (int)(unique(xs, xs+25)-xs);
                int sc = d * 2 + (is_in_deg(X, 1LL<<(k+1)) ? 0 : 1);
                good.push_back({sc, un});
            }
            sort(good.begin(), good.end(), [](auto& a, auto& b){ return a.first < b.first; });
            for (const auto& [sc, un] : good) stk.push_back({k+1, un});
        }
    }
    cout << "total_newt=" << total_newt << " dists20:";
    for (int d : all_d20) cout << " " << d;
    cout << "\n";
    return 0;
}
