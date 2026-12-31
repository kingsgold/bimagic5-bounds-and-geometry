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
static array<i64, 14> U_J{};
static array<i64, 25> Y_0{}; // X_J = sum U_J * B14 = J_5 + 5 * Y_0, with S1(X_J) = 0, S1(Y_0) = -1 identically in Z!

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
static i64 modp(i64 x, i64 m) { i64 r = x % m; return r < 0 ? r + m : r; }
static i64 invmod(i64 a, i64 m) {
    a = modp(a, m); i64 t=0, nt=1, r=m, nr=a;
    while (nr) { i64 q=r/nr, tmp=t-q*nt; t=nt; nt=tmp; tmp=r-q*nr; r=nr; nr=tmp; }
    return t < 0 ? t + m : t;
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
        int piv=-1;for(int i=r;i<25;++i)if(A[i][c]%5!=0){piv=i;break;}
        for(int j=c;j<15;++j)swap(A[r][j],A[piv][j]);
        i64 inv=invmod(A[r][c],mod);
        for(int j=c;j<15;++j)A[r][j]=(i128)A[r][j]*inv%mod;
        for(int i=0;i<25;++i)if(i!=r&&A[i][c]!=0){i64 f=A[i][c];for(int j=c;j<15;++j)A[i][j]=modp(A[i][j]-(i128)f*A[r][j],mod);}
        ++r;
    }
    array<i64,14> u{}; for(int i=0;i<14;++i)u[i]=A[i][14];
    for(int i=14;i<25;++i) if(A[i][14]%mod!=0){ cerr<<"SOLVE_U ERROR! mod="<<mod<<" rem="<<A[i][14]<<"\n"; exit(1); }
    return u;
}

// Convert Xf (mod 5^{k_w+1}, with Xf[t]===c mod 5) -> canonical X mod 5^{k_w+1} (X[0]=1), then reconstruct exact integer W with S1(W)=-1!
static pair<array<i64, 25>, array<i64, 25>> canon_X_and_exact_W(const i64 Xf[25], i64 mod_kw, i64 mod_x) {
    array<i64,25> best; best.fill(mod_x+1);
    for(const auto& g:G32)for(int sgn:{1,-1}){
        i64 Y0v = modp(sgn*Xf[g[0]], mod_x);
        i64 inv = invmod(Y0v, mod_x);
        array<i64,25> cand;
        for(int t=0;t<25;++t) cand[t] = (i128)modp(sgn*Xf[g[t]], mod_x) * inv % mod_x;
        if(cand<best) best=cand;
    }
    auto u = solve_u(best.data(), mod_x);
    array<i64, 25> W_ex{};
    for(int t=0;t<25;++t) W_ex[t] = Y_0[t];
    for(int a=0;a<14;++a){
        i64 wa = modp((u[a] - U_J[a]) / 5, mod_kw);
        for(int t=0;t<25;++t) W_ex[t] += wa * B14[a][t];
    }
    return {best, W_ex};
}

static bool get_W_lift_space(const array<i64, 25>& W, int k_w, array<int, 14>& part, vector<array<int, 14>>& basis) {
    i64 pk = 1; for (int i=0;i<k_w;++i) pk*=5;
    i64 Wm[5][5]; for(int r=0;r<5;++r)for(int c=0;c<5;++c)Wm[r][c]=W[r*5+c];
    i64 d01=0; for(int r=0;r<5;++r) d01+=Wm[r][0]*Wm[r][1];
    i64 s0=0; for(int t=0;t<5;++t) s0+=W[LINES[0][t]]*W[LINES[0][t]];
    i64 mw = s0 - d01;
    vector<array<int, 15>> M;
    for(int li=1;li<12;++li){
        i64 sl=0;for(int t=0;t<5;++t)sl+=W[LINES[li][t]]*W[LINES[li][t]];
        i64 val=sl-s0; if(val%pk!=0)return false;
        array<int,15> row{}; row[14]=(int)modp(-(val/pk),5);
        for(int a=0;a<14;++a){i64 dv=0;for(int t=0;t<5;++t)dv+=W[LINES[li][t]]*B14[a][LINES[li][t]]-W[LINES[0][t]]*B14[a][LINES[0][t]];row[a]=(int)modp(2*dv,5);}
        M.push_back(row);
    }
    for(int i=0;i<5;++i)for(int j=i;j<5;++j){
        if(i==0&&j==1)continue;
        i64 dij=0;for(int r=0;r<5;++r)dij+=Wm[r][i]*Wm[r][j];
        i64 tgt = (i==j)?s0:d01; i64 val=dij-tgt; if(val%pk!=0)return false;
        array<int,15> row{}; row[14]=(int)modp(-(val/pk),5);
        for(int a=0;a<14;++a){
            i64 dc=0, dtgt=0; for(int r=0;r<5;++r) dc+=Wm[r][i]*B14[a][r*5+j]+B14[a][r*5+i]*Wm[r][j];
            if(i==j) for(int t=0;t<5;++t) dtgt+=2*W[LINES[0][t]]*B14[a][LINES[0][t]];
            else for(int r=0;r<5;++r) dtgt+=Wm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Wm[r][1];
            row[a]=(int)modp(dc-dtgt,5);
        }
        M.push_back(row);
    }
    for(int i=0;i<5;++i)for(int j=i;j<5;++j){
        i64 dij=0;for(int r=0;r<5;++r)dij+=Wm[i][r]*Wm[j][r];
        i64 tgt = (i==j)?s0:d01; i64 val=dij-tgt; if(val%pk!=0)return false;
        array<int,15> row{}; row[14]=(int)modp(-(val/pk),5);
        for(int a=0;a<14;++a){
            i64 dr=0, dtgt=0; for(int r=0;r<5;++r) dr+=Wm[i][r]*B14[a][j*5+r]+B14[a][i*5+r]*Wm[j][r];
            if(i==j) for(int t=0;t<5;++t) dtgt+=2*W[LINES[0][t]]*B14[a][LINES[0][t]];
            else for(int r=0;r<5;++r) dtgt+=Wm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Wm[r][1];
            row[a]=(int)modp(dr-dtgt,5);
        }
        M.push_back(row);
    }
    i128 dM0=det_M_128(Wm), val_det=dM0 + (i128)mw*mw;
    if(val_det%pk!=0)return false;
    {
        array<int,15> row{}; row[14]=(int)modp((i64)(-(val_det/pk)%5),5);
        for(int a=0;a<14;++a){
            i64 W1m[5][5];for(int r=0;r<5;++r)for(int c=0;c<5;++c)W1m[r][c]=Wm[r][c]+pk*B14[a][r*5+c];
            i128 dd=(det_M_128(W1m)-dM0)/pk;
            i64 ds0=0;for(int t=0;t<5;++t)ds0+=2*W[LINES[0][t]]*B14[a][LINES[0][t]];
            i64 dd01=0;for(int r=0;r<5;++r)dd01+=Wm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Wm[r][1];
            row[a]=(int)modp((i64)((dd + (i128)2*mw*(ds0 - dd01))%5),5);
        }
        M.push_back(row);
    }
    int nr=(int)M.size(), pivc[14], rk=0;
    for(int c=0;c<14;++c){
        int piv=-1;for(int r=rk;r<nr;++r)if(M[r][c]!=0){piv=r;break;}
        if(piv<0)continue; swap(M[rk],M[piv]);
        i64 inv=invmod(M[rk][c],5); for(int j=c;j<15;++j)M[rk][j]=M[rk][j]*inv%5;
        for(int r=0;r<nr;++r)if(r!=rk&&M[r][c]!=0){int f=M[r][c];for(int j=c;j<15;++j)M[r][j]=modp(M[r][j]-f*M[rk][j],5);}
        pivc[rk++]=c;
    }
    for(int r=rk;r<nr;++r) if(M[r][14]!=0) return false;
    bool isp[14]={0};for(int r=0;r<rk;++r)isp[pivc[r]]=1;
    part.fill(0);for(int r=0;r<rk;++r)part[pivc[r]]=M[r][14];
    basis.clear();
    for(int c=0;c<14;++c)if(!isp[c]){array<int,14>bv{};bv[c]=1;for(int r=0;r<rk;++r)bv[pivc[r]]=(int)modp(-M[r][c],5);basis.push_back(bv);}
    return true;
}

// Exact linear SNF test at W3 (pk = 125, Mmod = 125, E = 3): checks F(W3)/125 + J(W3)*Y == 0 mod 125!
// Note: Since F(W3 + 125*Y) = F(W3) + 125*J(W3)*Y + 125^2*Q(Y), mod 5^6 = 125*125 this is 100% EXACT (necessary for ANY W6 lift)!
// Wait: if max_e <= 2, Y is determined mod 5^{3 - max_e} >= 5, giving exact W4 (mod 625) = W3 + 125*(Y mod 5) [only branching along e=3 kernel? No: Y mod 5 is unique if all diag_e < 3!].
static bool check_W3_snf_125(const array<i64, 25>& W, vector<int>& diag_out, array<i64, 25>& W5_out) {
    const i64 pk = 125, Mmod = 125; const int E = 3;
    i64 Wm[5][5]; for(int r=0;r<5;++r)for(int c=0;c<5;++c)Wm[r][c]=W[r*5+c];
    i64 d01=0; for(int r=0;r<5;++r) d01+=Wm[r][0]*Wm[r][1];
    i64 s0=0; for(int t=0;t<5;++t) s0+=W[LINES[0][t]]*W[LINES[0][t]];
    i64 mw = s0 - d01;
    vector<array<i64, 15>> M;
    for(int li=1;li<12;++li){
        i64 sl=0;for(int t=0;t<5;++t)sl+=W[LINES[li][t]]*W[LINES[li][t]];
        i64 val=sl-s0; if(val%pk!=0)return false;
        array<i64,15> row{}; row[14]=modp(-(val/pk), Mmod);
        for(int a=0;a<14;++a){i64 dv=0;for(int t=0;t<5;++t)dv+=W[LINES[li][t]]*B14[a][LINES[li][t]]-W[LINES[0][t]]*B14[a][LINES[0][t]];row[a]=modp(2*dv, Mmod);}
        M.push_back(row);
    }
    for(int i=0;i<5;++i)for(int j=i;j<5;++j){
        if(i==0&&j==1)continue;
        i64 dij=0;for(int r=0;r<5;++r)dij+=Wm[r][i]*Wm[r][j];
        i64 tgt = (i==j)?s0:d01; i64 val=dij-tgt; if(val%pk!=0)return false;
        array<i64,15> row{}; row[14]=modp(-(val/pk), Mmod);
        for(int a=0;a<14;++a){
            i64 dc=0, dtgt=0; for(int r=0;r<5;++r) dc+=Wm[r][i]*B14[a][r*5+j]+B14[a][r*5+i]*Wm[r][j];
            if(i==j) for(int t=0;t<5;++t) dtgt+=2*W[LINES[0][t]]*B14[a][LINES[0][t]];
            else for(int r=0;r<5;++r) dtgt+=Wm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Wm[r][1];
            row[a]=modp(dc-dtgt, Mmod);
        }
        M.push_back(row);
    }
    for(int i=0;i<5;++i)for(int j=i;j<5;++j){
        i64 dij=0;for(int r=0;r<5;++r)dij+=Wm[i][r]*Wm[j][r];
        i64 tgt = (i==j)?s0:d01; i64 val=dij-tgt; if(val%pk!=0)return false;
        array<i64,15> row{}; row[14]=modp(-(val/pk), Mmod);
        for(int a=0;a<14;++a){
            i64 dr=0, dtgt=0; for(int r=0;r<5;++r) dr+=Wm[i][r]*B14[a][j*5+r]+B14[a][i*5+r]*Wm[j][r];
            if(i==j) for(int t=0;t<5;++t) dtgt+=2*W[LINES[0][t]]*B14[a][LINES[0][t]];
            else for(int r=0;r<5;++r) dtgt+=Wm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Wm[r][1];
            row[a]=modp(dr-dtgt, Mmod);
        }
        M.push_back(row);
    }
    i128 dM0=det_M_128(Wm), val_det=dM0 + (i128)mw*mw;
    if(val_det%pk!=0) return false;
    {
        array<i64,15> row{}; row[14]=modp((i64)(-(val_det/pk)%Mmod), Mmod);
        for(int a=0;a<14;++a){
            i64 W1m[5][5]; for(int r=0;r<5;++r)for(int c=0;c<5;++c)W1m[r][c]=Wm[r][c]+Mmod*B14[a][r*5+c];
            i128 dd=(det_M_128(W1m)-dM0)/Mmod;
            i64 ds0=0; for(int t=0;t<5;++t) ds0+=2*W[LINES[0][t]]*B14[a][LINES[0][t]];
            i64 dd01=0; for(int r=0;r<5;++r) dd01+=Wm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Wm[r][1];
            row[a]=modp((i64)((dd + (i128)2*mw*(ds0 - dd01))%Mmod), Mmod);
        }
        M.push_back(row);
    }
    int nr=(int)M.size(); i64 V[14][14]; for(int i=0;i<14;++i)for(int j=0;j<14;++j)V[i][j]=(i==j?1:0);
    auto vp=[&](i64 x){x=modp(x,Mmod);if(x==0)return E;int v=0;while(x%5==0){x/=5;++v;}return v;};
    diag_out.clear(); int r_piv=0;
    for(int k=0;k<14;++k){
        int v=E,bi=-1,bj=-1;
        while(true){
            v=E;bi=-1;bj=-1;
            for(int i=k;i<nr;++i)for(int j=k;j<14;++j){int tv=vp(M[i][j]);if(tv<v){v=tv;bi=i;bj=j;if(v==0)break;}}
            if(bi<0)break;
            swap(M[k],M[bi]);for(int i=0;i<nr;++i)swap(M[i][k],M[i][bj]);for(int i=0;i<14;++i)swap(V[i][k],V[i][bj]);
            i64 pv=1;for(int t=0;t<v;++t)pv*=5;
            i64 invu=invmod(modp(M[k][k]/pv,Mmod),Mmod);
            for(int j=k;j<15;++j)M[k][j]=(i128)M[k][j]*invu%Mmod;
            for(int i=k+1;i<nr;++i){i64 q=modp(M[i][k]/pv,Mmod);if(q)for(int j=k;j<15;++j)M[i][j]=modp(M[i][j]-(i128)q*M[k][j],Mmod);}
            for(int j=k+1;j<14;++j){i64 q=modp(M[k][j]/pv,Mmod);if(q){for(int i=k;i<nr;++i)M[i][j]=modp(M[i][j]-(i128)q*M[i][k],Mmod);for(int i=0;i<14;++i)V[i][j]=modp(V[i][j]-(i128)q*V[i][k],Mmod);}}
            bool done=true;for(int i=k+1;i<nr;++i)if(M[i][k]!=0)done=false;for(int j=k+1;j<14;++j)if(M[k][j]!=0)done=false;if(done)break;
        }
        if(bi<0)break; diag_out.push_back(v); ++r_piv;
    }
    i64 Z[14]={0};
    for(int i=0;i<r_piv;++i){
        int e=diag_out[i];
        if(e>=E){if(M[i][14]%Mmod!=0)return false; Z[i]=0;}
        else{i64 pe=1;for(int t=0;t<e;++t)pe*=5;if(M[i][14]%pe!=0)return false; Z[i]=(M[i][14]/pe)%Mmod;}
    }
    for(int i=r_piv;i<nr;++i) if(M[i][14]%Mmod!=0) return false;
    i64 Y[14]={0}; for(int i=0;i<14;++i)for(int j=0;j<14;++j)Y[i]=modp(Y[i]+(i128)V[i][j]*Z[j],Mmod);
    for(int t=0;t<25;++t){ i64 dw=0; for(int a=0;a<14;++a) dw+=Y[a]*B14[a][t]; W5_out[t] = W[t] + 125*dw; }
    return true;
}

// One-shot SNF from W (exact S1=-1 in Z, solved to 5^4) -> W8 (mod 5^8, X9 mod 5^9 in V_0(Z)!)
static bool check_W4_to_W8_snf(const array<i64, 25>& W, array<i64, 25>& W8_sample, int& max_e) {
    const i64 pk = 625, Mmod = 625; const int E = 4;
    i64 Wm[5][5]; for(int r=0;r<5;++r)for(int c=0;c<5;++c)Wm[r][c]=W[r*5+c];
    i64 d01=0; for(int r=0;r<5;++r) d01+=Wm[r][0]*Wm[r][1];
    i64 s0=0; for(int t=0;t<5;++t) s0+=W[LINES[0][t]]*W[LINES[0][t]];
    i64 mw = s0 - d01;
    vector<array<i64, 15>> M;
    for(int li=1;li<12;++li){
        i64 sl=0;for(int t=0;t<5;++t)sl+=W[LINES[li][t]]*W[LINES[li][t]];
        i64 val=sl-s0; if(val%pk!=0)return false;
        array<i64,15> row{}; row[14]=modp(-(val/pk), Mmod);
        for(int a=0;a<14;++a){i64 dv=0;for(int t=0;t<5;++t)dv+=W[LINES[li][t]]*B14[a][LINES[li][t]]-W[LINES[0][t]]*B14[a][LINES[0][t]];row[a]=modp(2*dv, Mmod);}
        M.push_back(row);
    }
    for(int i=0;i<5;++i)for(int j=i;j<5;++j){
        if(i==0&&j==1)continue;
        i64 dij=0;for(int r=0;r<5;++r)dij+=Wm[r][i]*Wm[r][j];
        i64 tgt = (i==j)?s0:d01; i64 val=dij-tgt; if(val%pk!=0)return false;
        array<i64,15> row{}; row[14]=modp(-(val/pk), Mmod);
        for(int a=0;a<14;++a){
            i64 dc=0, dtgt=0; for(int r=0;r<5;++r) dc+=Wm[r][i]*B14[a][r*5+j]+B14[a][r*5+i]*Wm[r][j];
            if(i==j) for(int t=0;t<5;++t) dtgt+=2*W[LINES[0][t]]*B14[a][LINES[0][t]];
            else for(int r=0;r<5;++r) dtgt+=Wm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Wm[r][1];
            row[a]=modp(dc-dtgt, Mmod);
        }
        M.push_back(row);
    }
    for(int i=0;i<5;++i)for(int j=i;j<5;++j){
        i64 dij=0;for(int r=0;r<5;++r)dij+=Wm[i][r]*Wm[j][r];
        i64 tgt = (i==j)?s0:d01; i64 val=dij-tgt; if(val%pk!=0)return false;
        array<i64,15> row{}; row[14]=modp(-(val/pk), Mmod);
        for(int a=0;a<14;++a){
            i64 dr=0, dtgt=0; for(int r=0;r<5;++r) dr+=Wm[i][r]*B14[a][j*5+r]+B14[a][i*5+r]*Wm[j][r];
            if(i==j) for(int t=0;t<5;++t) dtgt+=2*W[LINES[0][t]]*B14[a][LINES[0][t]];
            else for(int r=0;r<5;++r) dtgt+=Wm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Wm[r][1];
            row[a]=modp(dr-dtgt, Mmod);
        }
        M.push_back(row);
    }
    i128 dM0=det_M_128(Wm), val_det=dM0 + (i128)mw*mw;
    if(val_det%pk!=0) return false;
    {
        array<i64,15> row{}; row[14]=modp((i64)(-(val_det/pk)%Mmod), Mmod);
        for(int a=0;a<14;++a){
            i64 W1m[5][5]; for(int r=0;r<5;++r)for(int c=0;c<5;++c)W1m[r][c]=Wm[r][c]+Mmod*B14[a][r*5+c];
            i128 dd=(det_M_128(W1m)-dM0)/Mmod;
            i64 ds0=0; for(int t=0;t<5;++t) ds0+=2*W[LINES[0][t]]*B14[a][LINES[0][t]];
            i64 dd01=0; for(int r=0;r<5;++r) dd01+=Wm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Wm[r][1];
            row[a]=modp((i64)((dd + (i128)2*mw*(ds0 - dd01))%Mmod), Mmod);
        }
        M.push_back(row);
    }
    int nr=(int)M.size(); i64 V[14][14]; for(int i=0;i<14;++i)for(int j=0;j<14;++j)V[i][j]=(i==j?1:0);
    auto vp=[&](i64 x){x=modp(x,Mmod);if(x==0)return E;int v=0;while(x%5==0){x/=5;++v;}return v;};
    vector<int> diag; int r_piv=0;
    for(int k=0;k<14;++k){
        int v=E,bi=-1,bj=-1;
        while(true){
            v=E;bi=-1;bj=-1;
            for(int i=k;i<nr;++i)for(int j=k;j<14;++j){int tv=vp(M[i][j]);if(tv<v){v=tv;bi=i;bj=j;if(v==0)break;}}
            if(bi<0)break;
            swap(M[k],M[bi]);for(int i=0;i<nr;++i)swap(M[i][k],M[i][bj]);for(int i=0;i<14;++i)swap(V[i][k],V[i][bj]);
            i64 pv=1;for(int t=0;t<v;++t)pv*=5;
            i64 invu=invmod(modp(M[k][k]/pv,Mmod),Mmod);
            for(int j=k;j<15;++j)M[k][j]=(i128)M[k][j]*invu%Mmod;
            for(int i=k+1;i<nr;++i){i64 q=modp(M[i][k]/pv,Mmod);if(q)for(int j=k;j<15;++j)M[i][j]=modp(M[i][j]-(i128)q*M[k][j],Mmod);}
            for(int j=k+1;j<14;++j){i64 q=modp(M[k][j]/pv,Mmod);if(q){for(int i=k;i<nr;++i)M[i][j]=modp(M[i][j]-(i128)q*M[i][k],Mmod);for(int i=0;i<14;++i)V[i][j]=modp(V[i][j]-(i128)q*V[i][k],Mmod);}}
            bool done=true;for(int i=k+1;i<nr;++i)if(M[i][k]!=0)done=false;for(int j=k+1;j<14;++j)if(M[k][j]!=0)done=false;if(done)break;
        }
        if(bi<0)break; diag.push_back(v); ++r_piv;
    }
    i64 Z[14]={0}; max_e=0;
    for(int i=0;i<r_piv;++i){
        int e=diag[i]; max_e=max(max_e, e);
        if(e>=E){if(M[i][14]%Mmod!=0)return false; Z[i]=0;}
        else{i64 pe=1;for(int t=0;t<e;++t)pe*=5;if(M[i][14]%pe!=0)return false; Z[i]=(M[i][14]/pe)%Mmod;}
    }
    for(int i=r_piv;i<nr;++i) if(M[i][14]%Mmod!=0) return false;
    i64 Y[14]={0}; for(int i=0;i<14;++i)for(int j=0;j<14;++j)Y[i]=modp(Y[i]+(i128)V[i][j]*Z[j],Mmod);
    for(int t=0;t<25;++t){ i64 dw=0; for(int a=0;a<14;++a) dw+=Y[a]*B14[a][t]; W8_sample[t] = W[t] + Mmod*dw; }
    return true;
}

int main() {
    build_g32();
    int n_lat, n_s5; cin >> n_lat >> n_s5;
    B14.resize(14); for(int a=0;a<14;++a)for(int k=0;k<25;++k)cin>>B14[a][k];
    LATINS.resize(n_lat); for(int i=0;i<n_lat;++i)for(int k=0;k<25;++k)cin>>LATINS[i][k];
    S5.resize(n_s5); for(int i=0;i<n_s5;++i)for(int j=0;j<5;++j)cin>>S5[i][j];

    i64 J5_25[25]; for(int t=0;t<25;++t) J5_25[t]=1;
    U_J = solve_u(J5_25, 5);
    i64 XJ[25]={0}; for(int a=0;a<14;++a)for(int t=0;t<25;++t) XJ[t]+=U_J[a]*B14[a][t];
    for(int t=0;t<25;++t) Y_0[t] = (XJ[t] - 1) / 5;

    vector<array<int, 5>> rows_by_s2[5];
    for(int a=0;a<5;++a)for(int b=0;b<5;++b)for(int c=0;c<5;++c)for(int d=0;d<5;++d){
        int e=modp(4-(a+b+c+d),5); rows_by_s2[(a*a+b*b+c*c+d*d+e*e)%5].push_back({a,b,c,d,e});
    }
    map<array<i64,25>, array<i64,25>> w1_orbs; // canon(X mod 25) -> exact W_ex (S1=-1 in Z)
    for(int s2w=0;s2w<5;++s2w){
        int coff=modp(s2w-1,5); const auto& r0s=rows_by_s2[s2w];
        for(const auto& r0:r0s){
            vector<array<int,5>> r1s; for(const auto& v:r0s)if((r0[0]*v[0]+r0[1]*v[1]+r0[2]*v[2]+r0[3]*v[3]+r0[4]*v[4])%5==coff)r1s.push_back(v);
            for(const auto& r1:r1s){
                vector<array<int,5>> r2s; for(const auto& v:r1s)if((r1[0]*v[0]+r1[1]*v[1]+r1[2]*v[2]+r1[3]*v[3]+r1[4]*v[4])%5==coff)r2s.push_back(v);
                for(const auto& r2:r2s)for(const auto& r3:r2s){
                    if((r2[0]*r3[0]+r2[1]*r3[1]+r2[2]*r3[2]+r2[3]*r3[3]+r2[4]*r3[4])%5!=coff)continue;
                    int W[5][5]; for(int c=0;c<5;++c){W[0][c]=r0[c];W[1][c]=r1[c];W[2][c]=r2[c];W[3][c]=r3[c];W[4][c]=modp(4-(r0[c]+r1[c]+r2[c]+r3[c]),5);}
                    int Wf[25]; for(int r=0;r<5;++r)for(int c=0;c<5;++c)Wf[r*5+c]=W[r][c];
                    bool ok=true;
                    for(int li=0;li<12&&ok;++li){int s1=0,s2=0;for(int t=0;t<5;++t){int v=Wf[LINES[li][t]];s1=(s1+v)%5;s2=(s2+v*v)%5;}if(s1!=4||s2!=s2w)ok=false;}
                    for(int i=0;i<5&&ok;++i)for(int j=i;j<5&&ok;++j){int tgt=(i==j)?s2w:coff;int dc=0,dr=0;for(int r=0;r<5;++r){dc=(dc+W[r][i]*W[r][j])%5;dr=(dr+W[i][r]*W[j][r])%5;}if(dc!=tgt||dr!=tgt)ok=false;}
                    if(!ok)continue;
                    i64 W64[5][5];for(int r=0;r<5;++r)for(int c=0;c<5;++c)W64[r][c]=W[r][c];
                    if(modp((i64)det_M_128(W64),5)!=4)continue;
                    i64 X25[25]; for(int t=0;t<25;++t) X25[t]=1+5*Wf[t];
                    auto [cx, wx] = canon_X_and_exact_W(X25, 5, 25);
                    w1_orbs.emplace(cx, wx);
                }
            }
        }
    }
    cout << "V_0-exact W1 orbs (mod 25): " << w1_orbs.size() << "\n" << flush;

    map<array<i64,25>, array<i64,25>> w2_out, w2_all;
    for(const auto& [cx1, W0] : w1_orbs){
        array<int,14> part; vector<array<int,14>> basis;
        if(!get_W_lift_space(W0, 1, part, basis)) continue;
        int nb=(int)basis.size(); i64 tot=1; for(int i=0;i<nb;++i)tot*=5;
        for(i64 m=0;m<tot;++m){
            i64 tmp=m; int u[14]; for(int t=0;t<14;++t)u[t]=part[t];
            for(int b=0;b<nb;++b){int c=(int)(tmp%5);tmp/=5;if(c)for(int t=0;t<14;++t)u[t]+=c*basis[b][t];}
            i64 X3[25]; for(int t=0;t<25;++t){i64 dw=0;for(int a=0;a<14;++a)dw+=modp(u[a],5)*B14[a][t]; X3[t]=1+5*(W0[t]+5*dw);}
            auto [cx, wx] = canon_X_and_exact_W(X3, 25, 125);
            if(w2_all.emplace(cx, wx).second && !is_in_deg(cx.data(), 125)) w2_out.emplace(cx, wx);
        }
    }
    cout << "V_0-exact W2 orbs (mod 125): total=" << w2_all.size() << " out=" << w2_out.size() << "\n" << flush;

    map<array<i64,25>, array<i64,25>> w3_orbs;
    for(const auto& [cx2, W2] : w2_out){
        array<int,14> part; vector<array<int,14>> basis;
        if(!get_W_lift_space(W2, 2, part, basis)) continue;
        int nb=(int)basis.size(); i64 tot=1; for(int i=0;i<nb;++i)tot*=5;
        for(i64 m=0;m<tot;++m){
            i64 tmp=m; int u[14]; for(int t=0;t<14;++t)u[t]=part[t];
            for(int b=0;b<nb;++b){int c=(int)(tmp%5);tmp/=5;if(c)for(int t=0;t<14;++t)u[t]+=c*basis[b][t];}
            i64 X4[25]; for(int t=0;t<25;++t){i64 dw=0;for(int a=0;a<14;++a)dw+=modp(u[a],5)*B14[a][t]; X4[t]=1+5*(W2[t]+25*dw);}
            auto [cx, wx] = canon_X_and_exact_W(X4, 125, 625);
            w3_orbs.emplace(cx, wx);
        }
    }
    cout << "V_0-exact W3 orbs (mod 625) from out: " << w3_orbs.size() << "\n" << flush;

    cout << "Testing W3 -> W6 SNF mod 125 on " << w3_orbs.size() << " W3 orbs...\n" << flush;
    vector<array<i64, 25>> w3_pass;
    map<int, int> w3_rk_hist;
    for(const auto& [cx3, W3] : w3_orbs){
        vector<int> diag; array<i64, 25> W5s;
        if(check_W3_snf_125(W3, diag, W5s)) {
            w3_pass.push_back(W3);
            w3_rk_hist[(int)diag.size()]++;
        }
    }
    cout << "W3 passing SNF mod 125: " << w3_pass.size() << " rks:";
    for(auto [rk, c] : w3_rk_hist) cout << " " << rk << ":" << c;
    cout << "\n" << flush;

    map<array<i64,25>, array<i64,25>> w4_surv;
    for(const auto& W3 : w3_pass){
        array<int,14> part; vector<array<int,14>> basis;
        if(!get_W_lift_space(W3, 3, part, basis)) continue;
        int nb=(int)basis.size(); i64 tot=1; for(int i=0;i<nb;++i)tot*=5;
        for(i64 m=0;m<tot;++m){
            i64 tmp=m; int u[14]; for(int t=0;t<14;++t)u[t]=part[t];
            for(int b=0;b<nb;++b){int c=(int)(tmp%5);tmp/=5;if(c)for(int t=0;t<14;++t)u[t]+=c*basis[b][t];}
            array<i64, 25> W4;
            for(int t=0;t<25;++t){i64 dw=0;for(int a=0;a<14;++a)dw+=modp(u[a],5)*B14[a][t]; W4[t]=W3[t]+125*dw;}
            array<int,14> p4; vector<array<int,14>> b4;
            if(get_W_lift_space(W4, 4, p4, b4)) {
                i64 X5[25]; for(int t=0;t<25;++t) X5[t]=1+5*W4[t];
                auto [cx, wx] = canon_X_and_exact_W(X5, 625, 3125);
                w4_surv.emplace(cx, wx);
            }
        }
    }
    cout << "V_0-exact W4 orbs surviving to k_w=5: " << w4_surv.size() << "\n" << flush;

    int surv_w8 = 0, max_d_w8 = 0;
    map<int, int> m25_hist;
    set<int> printed;
    for(const auto& [cx4, W4] : w4_surv){
        array<i64, 25> W8; int max_e = 0;
        if(check_W4_to_W8_snf(W4, W8, max_e)){
            ++surv_w8;
            i64 X9[25]; for(int t=0;t<25;++t) X9[t]=1+5*W8[t];
            auto u9 = solve_u(X9, 1953125LL);
            i64 X9m[25]; for(int t=0;t<25;++t) X9m[t]=modp(X9[t], 1953125LL);
            set<i64> vs(X9m, X9m+25);
            max_d_w8 = max(max_d_w8, (int)vs.size());
            i64 d01=0; for(int r=0;r<5;++r) d01 += (i128)X9[r*5+0]*X9[r*5+1]%1953125LL;
            int m25 = (int)modp((-modp(d01, 1953125LL))/5, 25);
            if(!is_in_deg(X9m, 1953125LL)){
                m25_hist[m25]++;
                if((int)vs.size()==25 && printed.find(m25)==printed.end()){
                    printed.insert(m25);
                    cout << "V0_EXACT_U9_WIT m25=" << m25 << " max_e_W=" << max_e << " u9=[";
                    for(int a=0;a<14;++a) cout << u9[a] << (a<13?",":"");
                    cout << "]\n" << flush;
                }
            }
        }
    }
    cout << "Total V0-exact W4->W8 SNF survivors: " << surv_w8 << " max_dist_X9=" << max_d_w8 << " m25_hist:";
    for(auto [kv, cnt] : m25_hist) cout << " " << kv << ":" << cnt;
    cout << "\n";
    return 0;
}
