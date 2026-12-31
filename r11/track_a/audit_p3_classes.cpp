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
static array<i64, 14> solve_u(const i64 Xf[25], i64 mod, int p) {
    i64 A[25][15];
    for(int t=0;t<25;++t){for(int a=0;a<14;++a)A[t][a]=modp(B14[a][t],mod);A[t][14]=modp(Xf[t],mod);}
    int r=0;
    for(int c=0;c<14;++c){
        int piv=-1;for(int i=r;i<25;++i)if(A[i][c]%p!=0){piv=i;break;}
        for(int j=c;j<15;++j)swap(A[r][j],A[piv][j]);
        i64 inv=invmod(A[r][c],mod);
        for(int j=c;j<15;++j)A[r][j]=(i128)A[r][j]*inv%mod;
        for(int i=0;i<25;++i)if(i!=r&&A[i][c]!=0){i64 f=A[i][c];for(int j=c;j<15;++j)A[i][j]=modp(A[i][j]-(i128)f*A[r][j],mod);}
        ++r;
    }
    array<i64,14> u{}; for(int i=0;i<14;++i)u[i]=A[i][14]; return u;
}

static bool get_u_lift_space(const array<i64, 14>& u, int p, int k, int& rk_out, array<int, 14>& part, vector<array<int, 14>>& basis) {
    i64 pk=1; for(int i=0;i<k;++i) pk*=p;
    i64 Xf[25]={0}; for(int a=0;a<14;++a)for(int t=0;t<25;++t)Xf[t]+=u[a]*B14[a][t];
    i64 Xm[5][5]; for(int r=0;r<5;++r)for(int c=0;c<5;++c)Xm[r][c]=Xf[r*5+c];
    i64 d01=0; for(int r=0;r<5;++r)d01+=Xm[r][0]*Xm[r][1];
    i64 k0=-d01; i64 s0=0; for(int t=0;t<5;++t)s0+=Xf[LINES[0][t]]*Xf[LINES[0][t]];
    int i0=0; while(i0<14 && u[i0]%p==0) ++i0;
    vector<array<int, 15>> M;
    {array<int,15> rf{}; rf[i0]=1; M.push_back(rf);}
    for(int li=1;li<12;++li){
        i64 sl=0;for(int t=0;t<5;++t)sl+=Xf[LINES[li][t]]*Xf[LINES[li][t]];
        i64 val=sl-s0; if(val%pk!=0)return false;
        array<int,15> row{}; row[14]=(int)modp(-(val/pk),p);
        for(int a=0;a<14;++a){i64 dv=0;for(int t=0;t<5;++t)dv+=Xf[LINES[li][t]]*B14[a][LINES[li][t]]-Xf[LINES[0][t]]*B14[a][LINES[0][t]];row[a]=(int)modp(2*dv,p);}
        M.push_back(row);
    }
    for(int i=0;i<5;++i)for(int j=i;j<5;++j){
        if(i==0&&j==1)continue;
        i64 dij=0;for(int r=0;r<5;++r)dij+=Xm[r][i]*Xm[r][j];
        i64 f=(i==j)?4:-1; i64 val=dij-f*k0; if(val%pk!=0)return false;
        array<int,15> row{}; row[14]=(int)modp(-(val/pk),p);
        for(int a=0;a<14;++a){i64 dc=0,dk0=0;for(int r=0;r<5;++r){dc+=Xm[r][i]*B14[a][r*5+j]+B14[a][r*5+i]*Xm[r][j];dk0-=Xm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Xm[r][1];}row[a]=(int)modp(dc-f*dk0,p);}
        M.push_back(row);
    }
    for(int i=0;i<5;++i)for(int j=i;j<5;++j){
        i64 dij=0;for(int r=0;r<5;++r)dij+=Xm[i][r]*Xm[j][r];
        i64 f=(i==j)?4:-1; i64 val=dij-f*k0; if(val%pk!=0)return false;
        array<int,15> row{}; row[14]=(int)modp(-(val/pk),p);
        for(int a=0;a<14;++a){i64 dr=0,dk0=0;for(int r=0;r<5;++r){dr+=Xm[i][r]*B14[a][j*5+r]+B14[a][i*5+r]*Xm[j][r];dk0-=Xm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Xm[r][1];}row[a]=(int)modp(dr-f*dk0,p);}
        M.push_back(row);
    }
    i128 dM0=det_M_128(Xm), val_det=dM0+(i128)25*k0*k0;
    if(val_det%pk!=0)return false;
    {
        array<int,15> row{}; row[14]=(int)modp((i64)(-(val_det/pk)%p),p);
        for(int a=0;a<14;++a){i64 X1m[5][5];for(int r=0;r<5;++r)for(int c=0;c<5;++c)X1m[r][c]=Xm[r][c]+pk*B14[a][r*5+c];
            i128 dd=(det_M_128(X1m)-dM0)/pk; i64 dk0=0;for(int r=0;r<5;++r)dk0-=Xm[r][0]*B14[a][r*5+1]+B14[a][r*5+0]*Xm[r][1];
            row[a]=(int)modp((i64)((dd+(i128)50*k0*dk0)%p),p);}
        M.push_back(row);
    }
    int nr=(int)M.size(), pivc[14], rk=0;
    for(int c=0;c<14;++c){
        int piv=-1; for(int r=rk;r<nr;++r)if(M[r][c]!=0){piv=r;break;}
        if(piv<0)continue; swap(M[rk],M[piv]);
        i64 inv=invmod(M[rk][c],p); for(int j=c;j<15;++j)M[rk][j]=M[rk][j]*inv%p;
        for(int r=0;r<nr;++r)if(r!=rk&&M[r][c]!=0){int f=M[r][c];for(int j=c;j<15;++j)M[r][j]=modp(M[r][j]-f*M[rk][j],p);}
        pivc[rk++]=c;
    }
    for(int r=rk;r<nr;++r)if(M[r][14]!=0)return false;
    rk_out = rk;
    bool isp[14]={0}; for(int r=0;r<rk;++r)isp[pivc[r]]=1;
    part.fill(0); for(int r=0;r<rk;++r)part[pivc[r]]=M[r][14];
    basis.clear();
    for(int c=0;c<14;++c)if(!isp[c]){array<int,14>bv{};bv[c]=1;for(int r=0;r<rk;++r)bv[pivc[r]]=(int)modp(-M[r][c],p);basis.push_back(bv);}
    return true;
}

int main() {
    build_g32();
    int n_lat, n_s5; cin >> n_lat >> n_s5;
    B14.resize(14); for(int a=0;a<14;++a)for(int k=0;k<25;++k)cin>>B14[a][k];
    LATINS.resize(n_lat); for(int i=0;i<n_lat;++i)for(int k=0;k<25;++k)cin>>LATINS[i][k];
    S5.resize(n_s5); for(int i=0;i<n_s5;++i)for(int j=0;j<5;++j)cin>>S5[i][j];

    vector<array<i64, 14>> p3_pts;
    string tag;
    while (cin >> tag) {
        if (tag == "PT") {
            int p; cin >> p;
            i64 Xf[25]; for(int t=0;t<25;++t)cin>>Xf[t];
            if (p == 3) p3_pts.push_back(solve_u(Xf, 3, 3));
        } else { string dummy; getline(cin, dummy); }
    }
    cout << "p=3 F_3 pts: " << p3_pts.size() << "\n";
    // Exhaustively lift mod 3 -> mod 9 -> mod 27 -> mod 81 (with G32 dedup) and print k_mod3 & k_mod9 histograms of outside!
    set<array<i64, 25>> orbs;
    for (const auto& u : p3_pts) {
        i64 Xf[25]={0}; for(int a=0;a<14;++a)for(int t=0;t<25;++t)Xf[t]+=u[a]*B14[a][t];
        array<i64,25> best; best.fill(99);
        for(const auto& g:G32)for(int sgn:{1,-1}){
            i64 Y[25];int idx0=-1;
            for(int t=0;t<25;++t){Y[t]=modp(sgn*Xf[g[t]],3);if(idx0<0&&Y[t]%3!=0)idx0=t;}
            i64 inv=invmod(Y[idx0],3);
            array<i64,25> cand;for(int t=0;t<25;++t)cand[t]=Y[t]*inv%3;
            if(cand<best)best=cand;
        }
        orbs.insert(best);
    }
    cout << "p=3 F_3 canonical G32 orbs: " << orbs.size() << "\n";
    i64 mod = 3;
    for (int k = 1; k <= 3; ++k) {
        i64 nm = mod * 3;
        set<array<i64, 25>> nx;
        for (const auto& Xo : orbs) {
            auto u = solve_u(Xo.data(), mod, 3);
            int rk; array<int,14> part; vector<array<int,14>> basis;
            if (!get_u_lift_space(u, 3, k, rk, part, basis)) continue;
            int nb=(int)basis.size(); i64 tot=1; for(int i=0;i<nb;++i) tot*=3;
            for(i64 m=0;m<tot;++m){
                i64 tmp=m; array<i64,14> un; for(int t=0;t<14;++t)un[t]=part[t];
                for(int b=0;b<nb;++b){int c=(int)(tmp%3);tmp/=3;if(c)for(int t=0;t<14;++t)un[t]+=c*basis[b][t];}
                i64 Xf[25]={0};
                for(int t=0;t<25;++t){for(int a=0;a<14;++a)Xf[t]+=((u[a]+mod*modp(un[t],3))%nm)*B14[a][t];}
                // Wait: un[t] is du[t], fix bug: u[a]+mod*du[a]
                i64 Xf2[25]={0};
                for(int a=0;a<14;++a){i64 ua=(u[a]+mod*modp(un[a],3))%nm; for(int t=0;t<25;++t)Xf2[t]+=ua*B14[a][t];}
                array<i64,25> best; best.fill(nm+10);
                for(const auto& g:G32)for(int sgn:{1,-1}){
                    i64 Y[25];int idx0=-1;
                    for(int t=0;t<25;++t){Y[t]=modp(sgn*Xf2[g[t]],nm);if(idx0<0&&Y[t]%3!=0)idx0=t;}
                    i64 inv=invmod(Y[idx0],nm);
                    array<i64,25> cand;for(int t=0;t<25;++t)cand[t]=Y[t]*inv%nm;
                    if(cand<best)best=cand;
                }
                nx.insert(best);
            }
        }
        orbs.swap(nx); mod = nm;
        map<int, int> k9_out, k9_all;
        int out_cnt = 0;
        for (const auto& Xo : orbs) {
            i64 d01=0; for(int r=0;r<5;++r) d01+=Xo[r*5+0]*Xo[r*5+1];
            int k9 = (int)modp(-d01, min(mod, 9LL));
            k9_all[k9]++;
            if (!is_in_deg(Xo.data(), mod)) { ++out_cnt; k9_out[k9]++; }
        }
        cout << "p=3 k=" << (k+1) << " mod=" << mod << " orbs=" << orbs.size() << " out=" << out_cnt << " k_mod9_all:";
        for (auto [kv, c] : k9_all) cout << " " << kv << ":" << c;
        cout << " | k_mod9_out:";
        for (auto [kv, c] : k9_out) cout << " " << kv << ":" << c;
        cout << "\n" << flush;
    }
    // Find one k=7 (mod 2187) dist=25 outside witness for each k9 in {1,2,4,5,7,8}!
    set<int> got_k9;
    for (const auto& Xo : orbs) {
        if (got_k9.size() == 6) break;
        i64 d01 = 0; for (int r=0;r<5;++r) d01 += Xo[r*5+0]*Xo[r*5+1];
        int k9 = (int)modp(-d01, 9);
        if (got_k9.count(k9) || is_in_deg(Xo.data(), 81)) continue;
        auto u4 = solve_u(Xo.data(), 81, 3);
        vector<pair<int, array<i64, 14>>> stk{{4, u4}};
        int steps = 0;
        while (!stk.empty() && steps < 500) {
            auto [k, u] = stk.back(); stk.pop_back(); ++steps;
            if (k == 7) {
                i64 Xf[25]={0}; for(int a=0;a<14;++a) for(int t=0;t<25;++t) Xf[t]+=u[a]*B14[a][t];
                if (!is_in_deg(Xf, 2187)) {
                    set<i64> vals; for(int t=0;t<25;++t) vals.insert(modp(Xf[t], 2187));
                    if ((int)vals.size() == 25) {
                        got_k9.insert(k9);
                        cout << "WITNESS_P3_K7 k9=" << k9 << " u7=[";
                        for(int a=0;a<14;++a) cout << u[a] << (a<13?",":"");
                        cout << "]\n" << flush;
                        break;
                    }
                }
                continue;
            }
            int rk; array<int,14> part; vector<array<int,14>> basis;
            if (!get_u_lift_space(u, 3, k, rk, part, basis)) continue;
            int nb = (int)basis.size();
            i64 pk=1; for(int i=0;i<k;++i) pk*=3;
            i64 pk1 = pk * 3;
            i64 tot=1; for(int i=0;i<min(nb,3);++i) tot*=3;
            for(i64 m=0;m<tot;++m){
                i64 tmp=m; array<i64,14> un; for(int t=0;t<14;++t) un[t]=part[t];
                for(int b=0;b<min(nb,3);++b){int c=(int)(tmp%3);tmp/=3;if(c)for(int t=0;t<14;++t)un[t]+=c*basis[b][t];}
                for(int t=0;t<14;++t) un[t]=(u[t]+pk*modp(un[t],3))%pk1;
                stk.push_back({k+1, un});
            }
        }
    }
    return 0;
}
