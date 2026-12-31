#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <vector>

using namespace std;
using i64 = long long;

static const int LINES[12][5] = {
    {0,1,2,3,4}, {5,6,7,8,9}, {10,11,12,13,14}, {15,16,17,18,19}, {20,21,22,23,24},
    {0,5,10,15,20}, {1,6,11,16,21}, {2,7,12,17,22}, {3,8,13,18,23}, {4,9,14,19,24},
    {0,6,12,18,24}, {4,8,12,16,20}
};
static vector<array<int, 25>> B14, LATINS;
static vector<array<int, 5>> S5;

static inline int modp(i64 x, int p) {
    int r = (int)(x % p);
    return r < 0 ? r + p : r;
}
static int powmod(int a, int e, int p) {
    int r = 1; a = modp(a, p);
    while (e > 0) { if (e & 1) r = (int)((i64)r * a % p); a = (int)((i64)a * a % p); e >>= 1; }
    return r;
}
static int det_M_mod(const int X[5][5], int p) {
    i64 M[4][4];
    for (int a = 0; a < 4; ++a) {
        i64 acc = 0;
        for (int b = 0; b < 4; ++b) { acc = (acc + X[a][b] - X[a+1][b]) % p; M[a][b] = modp(acc, p); }
    }
    i64 res = 0; int perm[4] = {0,1,2,3};
    do {
        int inv = 0; for(int i=0;i<4;++i) for(int j=i+1;j<4;++j) if(perm[i]>perm[j]) ++inv;
        i64 term = M[0][perm[0]] * M[1][perm[1]] % p * M[2][perm[2]] % p * M[3][perm[3]] % p;
        res = (res + (inv % 2 == 0 ? term : -term)) % p;
    } while (next_permutation(perm, perm+4));
    return modp(res, p);
}
static bool is_in_deg(const int Xf[25], int p) {
    for (const auto& L : LATINS) {
        int sv[5]; bool sn[5] = {0}; bool ok = true;
        for (int k = 0; k < 25; ++k) { int s=L[k], v=modp(Xf[k], p); if(!sn[s]){sn[s]=1;sv[s]=v;}else if(sv[s]!=v){ok=0;break;} }
        if (ok) return true;
    }
    for (int px : {44, 75}) {
        const auto& pi = S5[px]; bool ok = true;
        for (int i = 0; i < 5 && ok; ++i) for (int j = i+1; j < 5; ++j)
            if (modp(Xf[pi[i]*5 + j] - Xf[pi[j]*5 + i], p) != 0) { ok = false; break; }
        if (ok) return true;
    }
    return false;
}
static int jrank11_mod(const int X[5][5], int p, const vector<int>& inv_tbl) {
    int Xf[25]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) Xf[r*5+c]=X[r][c];
    int A[11][14]; int r_idx = 0;
    for (int li : {10, 11}) {
        for (int a = 0; a < 14; ++a) {
            i64 v = 0;
            for (int t = 0; t < 5; ++t) v += (i64)Xf[LINES[li][t]] * B14[a][LINES[li][t]] - (i64)Xf[LINES[0][t]] * B14[a][LINES[0][t]];
            A[r_idx][a] = modp(2 * v, p);
        }
        ++r_idx;
    }
    for (int i = 0; i < 5; ++i) for (int j = i+1; j < 5; ++j) {
        if (i == 0 && j == 1) continue;
        for (int a = 0; a < 14; ++a) {
            i64 c = 0;
            for (int r = 0; r < 5; ++r)
                c += (i64)X[r][i]*B14[a][r*5+j] + (i64)B14[a][r*5+i]*X[r][j] - (i64)X[r][0]*B14[a][r*5+1] - (i64)B14[a][r*5+0]*X[r][1];
            A[r_idx][a] = modp(c, p);
        }
        ++r_idx;
    }
    int rk = 0;
    for (int c = 0; c < 14 && rk < 11; ++c) {
        int piv = -1; for (int r = rk; r < 11; ++r) if (A[r][c]) { piv = r; break; }
        if (piv < 0) continue;
        for (int j = c; j < 14; ++j) swap(A[rk][j], A[piv][j]);
        int inv = inv_tbl[A[rk][c]];
        for (int j = c; j < 14; ++j) A[rk][j] = (int)((i64)A[rk][j] * inv % p);
        for (int r = rk+1; r < 11; ++r) if (A[r][c]) {
            int f = A[r][c]; for (int j = c; j < 14; ++j) A[r][j] = modp(A[r][j] - (i64)f * A[rk][j], p);
        }
        ++rk;
    }
    return rk;
}
static bool full_check_fp(const int X[5][5], int kv, int p) {
    int Xf[25]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) Xf[r*5+c]=X[r][c];
    bool nz = false; for(int t=0;t<25;++t) if(Xf[t]!=0){nz=true;break;}
    if (!nz) return false;
    int s2_t = modp(4LL * kv, p);
    for (int li : {10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
        int s1 = 0, s2 = 0;
        for (int t = 0; t < 5; ++t) { int v=Xf[LINES[li][t]]; s1+=v; s2+=v*v; }
        if (s1 % p != 0 || s2 % p != s2_t) return false;
    }
    for (int i = 0; i < 5; ++i) for (int j = i; j < 5; ++j) {
        int target = (i == j) ? s2_t : modp(-kv, p);
        int d_col = 0, d_row = 0;
        for (int r = 0; r < 5; ++r) { d_col += X[r][i]*X[r][j]; d_row += X[i][r]*X[j][r]; }
        if (d_col % p != target || d_row % p != target) return false;
    }
    return det_M_mod(X, p) == modp(-25LL * kv % p * kv, p);
}

static void audit_prime(int p, int target_smooth) {
    auto t0 = chrono::steady_clock::now();
    vector<int> sqrt_tbl(p, -1), inv_tbl(p, 0);
    sqrt_tbl[0] = 0;
    for (int i = 1; i < p; ++i) {
        inv_tbl[i] = powmod(i, p - 2, p);
        int sq = (i * i) % p; if (sqrt_tbl[sq] == -1) sqrt_tbl[sq] = i;
    }

    auto canon = [&](const int X[5][5]) {
        array<int, 25> res{}; int sc = 0;
        for (int t = 0; t < 25; ++t) { int v = modp(X[t/5][t%5], p); if (v) { sc = inv_tbl[v]; break; } }
        for (int t = 0; t < 25; ++t) res[t] = (int)((i64)modp(X[t/5][t%5], p) * sc % p);
        return res;
    };

    // Part 1: exhaustive k = 0
    set<array<int, 25>> k0_pts;
    int k0_out = 0, k0_smooth = 0;
    vector<array<int, 25>> k0_samples;
    {
        vector<array<int, 5>> iso_pts;
        for (int fnz = 0; fnz < 4; ++fnz) {
            auto push_u = [&](int a0, int a1, int a2, int a3) {
                int a4 = modp(-(a0+a1+a2+a3), p);
                if ((a0*a0+a1*a1+a2*a2+a3*a3+a4*a4) % p == 0) iso_pts.push_back({a0,a1,a2,a3,a4});
            };
            if (fnz == 0) for (int a1=0;a1<p;++a1) for (int a2=0;a2<p;++a2) for (int a3=0;a3<p;++a3) push_u(1,a1,a2,a3);
            else if (fnz == 1) for (int a2=0;a2<p;++a2) for (int a3=0;a3<p;++a3) push_u(0,1,a2,a3);
            else if (fnz == 2) for (int a3=0;a3<p;++a3) push_u(0,0,1,a3);
            else push_u(0,0,0,1);
        }
        auto rec0 = [&](const int X[5][5]) {
            if (!full_check_fp(X, 0, p)) return;
            auto cx = canon(X);
            if (k0_pts.insert(cx).second) {
                if (!is_in_deg(cx.data(), p)) {
                    ++k0_out;
                    int Xm[5][5]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) Xm[r][c]=cx[r*5+c];
                    if (jrank11_mod(Xm, p, inv_tbl) == 11) {
                        ++k0_smooth;
                        if ((int)k0_samples.size() < target_smooth) k0_samples.push_back(cx);
                    }
                }
            }
        };
        if (p % 5 == 2 || p % 5 == 3) {
            for (const auto& u : iso_pts) for (const auto& v : iso_pts) {
                int X[5][5]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) X[r][c]=(u[r]*v[c])%p; rec0(X);
            }
        } else {
            set<array<int, 10>> planes; int n_iso = (int)iso_pts.size();
            for (int i=0;i<n_iso;++i) for(int j=i+1;j<n_iso;++j) {
                int dot=0; for(int t=0;t<5;++t) dot=(dot+iso_pts[i][t]*iso_pts[j][t])%p;
                if (dot != 0) continue;
                int B[2][5]; for(int t=0;t<5;++t){B[0][t]=iso_pts[i][t]; B[1][t]=iso_pts[j][t];}
                int rk=0;
                for(int c=0;c<5&&rk<2;++c){
                    int piv=-1; for(int r=rk;r<2;++r) if(B[r][c]){piv=r;break;}
                    if(piv<0) continue; for(int t=0;t<5;++t)swap(B[rk][t],B[piv][t]);
                    int inv=inv_tbl[B[rk][c]]; for(int t=0;t<5;++t)B[rk][t]=B[rk][t]*inv%p;
                    for(int r=0;r<2;++r)if(r!=rk&&B[r][c]){int f=B[r][c];for(int t=0;t<5;++t)B[r][t]=modp(B[r][t]-f*B[rk][t],p);}
                    ++rk;
                }
                array<int,10> key{}; for(int t=0;t<5;++t){key[t]=B[0][t];key[5+t]=B[1][t];} planes.insert(key);
            }
            vector<array<int, 10>> pl_vec(planes.begin(), planes.end());
            for (const auto& U : pl_vec) for (const auto& W : pl_vec) {
                int eq[2][4]={{0}};
                for(int i=0;i<5;++i){
                    eq[0][0]=(eq[0][0]+U[i]*W[i])%p; eq[0][1]=(eq[0][1]+U[i]*W[5+i])%p;
                    eq[0][2]=(eq[0][2]+U[5+i]*W[i])%p; eq[0][3]=(eq[0][3]+U[5+i]*W[5+i])%p;
                    int j=4-i;
                    eq[1][0]=(eq[1][0]+U[i]*W[j])%p; eq[1][1]=(eq[1][1]+U[i]*W[5+j])%p;
                    eq[1][2]=(eq[1][2]+U[5+i]*W[j])%p; eq[1][3]=(eq[1][3]+U[5+i]*W[5+j])%p;
                }
                int rk=0, pivc[2];
                for(int c=0;c<4&&rk<2;++c){
                    int piv=-1;for(int r=rk;r<2;++r)if(eq[r][c]){piv=r;break;}
                    if(piv<0)continue;for(int t=0;t<4;++t)swap(eq[rk][t],eq[piv][t]);
                    int inv=inv_tbl[eq[rk][c]];for(int t=0;t<4;++t)eq[rk][t]=eq[rk][t]*inv%p;
                    for(int r=0;r<2;++r)if(r!=rk&&eq[r][c]){int f=eq[r][c];for(int t=0;t<4;++t)eq[r][t]=modp(eq[r][t]-f*eq[rk][t],p);}
                    pivc[rk++]=c;
                }
                vector<int> frees; for(int c=0;c<4;++c){bool ip=0;for(int r=0;r<rk;++r)if(pivc[r]==c)ip=1;if(!ip)frees.push_back(c);}
                vector<array<int,4>> basis; for(int fc:frees){array<int,4> bv{};bv[fc]=1;for(int r=0;r<rk;++r)bv[pivc[r]]=modp(-eq[r][fc],p);basis.push_back(bv);}
                int nb=(int)basis.size();
                for(int fnz=0;fnz<nb;++fnz){
                    int rem=nb-1-fnz, tot=1; for(int i=0;i<rem;++i)tot*=p;
                    for(int m=0;m<tot;++m){
                        int cs[4]={0};cs[fnz]=1;int tmp=m;for(int j=fnz+1;j<nb;++j){cs[j]=tmp%p;tmp/=p;}
                        int A[4]={0};for(int b=0;b<nb;++b)for(int t=0;t<4;++t)A[t]=(A[t]+cs[b]*basis[b][t])%p;
                        int X[5][5]; for(int r=0;r<5;++r)for(int c=0;c<5;++c)X[r][c]=(A[0]*U[r]*W[c]+A[1]*U[r]*W[5+c]+A[2]*U[5+r]*W[c]+A[3]*U[5+r]*W[5+c])%p;
                        rec0(X);
                    }
                }
            }
        }
    }

    // Part 2: kv in {1, g_nr} fast search using orthogonal b1!
    int g_nr = 2; while (sqrt_tbl[g_nr] != -1) ++g_nr;
    int inv2 = (p + 1) / 2, inv3 = inv_tbl[3], inv4 = inv_tbl[4];
    vector<array<int, 5>> v1p;
    v1p.reserve((size_t)p*p*p*p);
    for(int a0=0;a0<p;++a0)for(int a1=0;a1<p;++a1)for(int a2=0;a2<p;++a2)for(int a3=0;a3<p;++a3)
        v1p.push_back({a0,a1,a2,a3,modp(-(a0+a1+a2+a3),p)});

    map<int, vector<array<int, 25>>> k_samples;
    for (int kv : {1, g_nr}) {
        int t_diag = modp(4 * kv, p), t_off = modp(-kv, p);
        vector<array<int, 5>> r0_list;
        for (const auto& v : v1p) if ((v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]+v[4]*v[4])%p == t_diag) r0_list.push_back(v);
        set<array<int, 25>> seen_k;
        bool done_k = false;
        for (const auto& r0 : r0_list) {
            if (done_k) break;
            // Orthogonal basis b1[0..2] of <1, r0>^perp
            int S1[2][5]; for(int c=0;c<5;++c){S1[0][c]=1;S1[1][c]=r0[c];}
            int rk1=0, piv1[2];
            for(int c=0;c<5&&rk1<2;++c){
                int piv=-1;for(int r=rk1;r<2;++r)if(S1[r][c]){piv=r;break;}
                if(piv<0)continue;for(int t=0;t<5;++t)swap(S1[rk1][t],S1[piv][t]);
                int inv=inv_tbl[S1[rk1][c]];for(int t=0;t<5;++t)S1[rk1][t]=S1[rk1][t]*inv%p;
                for(int r=0;r<2;++r)if(r!=rk1&&S1[r][c]){int f=S1[r][c];for(int t=0;t<5;++t)S1[r][t]=modp(S1[r][t]-f*S1[rk1][t],p);}
                piv1[rk1++]=c;
            }
            vector<int> fr1; for(int c=0;c<5;++c){bool ip=0;for(int r=0;r<rk1;++r)if(piv1[r]==c)ip=1;if(!ip)fr1.push_back(c);}
            array<int,5> b1[3]{};
            for(int k=0;k<3;++k){b1[k][fr1[k]]=1;for(int r=0;r<rk1;++r)b1[k][piv1[r]]=modp(-S1[r][fr1[k]],p);}
            auto dot5=[&](const array<int,5>&x,const array<int,5>&y){return (x[0]*y[0]+x[1]*y[1]+x[2]*y[2]+x[3]*y[3]+x[4]*y[4])%p;};
            int bn[3];
            for(int k=0;k<3;++k){
                bn[k]=dot5(b1[k],b1[k]);
                if(bn[k]==0){
                    for(int m=k+1;m<3&&bn[k]==0;++m){
                        int dm=dot5(b1[k],b1[m]), nm=dot5(b1[m],b1[m]);
                        for(int c=1;c<p;++c){int nn=(bn[k]+2*c*dm+c*c*nm)%p; if(nn!=0){for(int t=0;t<5;++t)b1[k][t]=(b1[k][t]+c*b1[m][t])%p; bn[k]=nn; break;}}
                    }
                }
                int inv_bk=inv_tbl[bn[k]];
                for(int m=k+1;m<3;++m){int fac=(int)((i64)dot5(b1[k],b1[m])*inv_bk%p); for(int t=0;t<5;++t)b1[m][t]=modp(b1[m][t]-fac*b1[k][t],p);}
            }
            int inv_bn2=inv_tbl[bn[2]], rhs_w1=modp(15LL*kv%p*inv4,p);
            int r1_0[5]; for(int t=0;t<5;++t) r1_0[t]=modp(-(i64)r0[t]*inv4,p);

            for (int c0=0; c0<p && !done_k; ++c0) {
                int rem0 = modp(rhs_w1 - (i64)c0*c0%p * bn[0], p);
                for (int c1=0; c1<p && !done_k; ++c1) {
                    int rem1 = modp((i64)(rem0 - (i64)c1*c1%p * bn[1]) * inv_bn2, p);
                    int c2_0 = sqrt_tbl[rem1]; if (c2_0 < 0) continue;
                    int c2_cands[2] = {c2_0, modp(-c2_0, p)}; int nc2 = (c2_0==0)?1:2;
                    for (int ci=0; ci<nc2 && !done_k; ++ci) {
                        int c2 = c2_cands[ci];
                        array<int, 5> r1;
                        for(int t=0;t<5;++t) r1[t]=(r1_0[t]+c0*b1[0][t]+c1*b1[1][t]+c2*b1[2][t])%p;
                        // Fast 2D perp of (c0*b1[0]+c1*b1[1]+c2*b1[2]) inside b1-coords!
                        int g0=(int)((i64)c0*bn[0]%p), g1=(int)((i64)c1*bn[1]%p), g2=(int)((i64)c2*bn[2]%p);
                        array<int, 5> e1{}, e2{};
                        if (g2 != 0) {
                            int f0=(int)((i64)g0*inv_tbl[g2]%p), f1=(int)((i64)g1*inv_tbl[g2]%p);
                            for(int t=0;t<5;++t){ e1[t]=modp(b1[0][t]-f0*b1[2][t],p); e2[t]=modp(b1[1][t]-f1*b1[2][t],p); }
                        } else if (g1 != 0) {
                            int f0=(int)((i64)g0*inv_tbl[g1]%p);
                            for(int t=0;t<5;++t){ e1[t]=b1[2][t]; e2[t]=modp(b1[0][t]-f0*b1[1][t],p); }
                        } else {
                            e1=b1[1]; e2=b1[2];
                        }
                        int n1=dot5(e1,e1);
                        if (n1 == 0) {
                            int d12=dot5(e1,e2), n2_0=dot5(e2,e2);
                            for(int c=1;c<p;++c){int nn=(2*c*d12+c*c*n2_0)%p; if(nn!=0){for(int t=0;t<5;++t)e1[t]=(e1[t]+c*e2[t])%p; n1=nn; break;}}
                        }
                        int d12=dot5(e1,e2);
                        int fac=(int)((i64)d12*inv_tbl[n1]%p);
                        for(int t=0;t<5;++t) e2[t]=modp(e2[t]-fac*e1[t],p);
                        int n2=dot5(e2,e2);
                        int inv_n2=inv_tbl[n2], rhs_uv=modp(10LL*kv*inv3,p);
                        int r2_0[5], r3_s[5];
                        for(int t=0;t<5;++t){ r2_0[t]=modp(-(i64)(r0[t]+r1[t])*inv3,p); }

                        for(int u=0; u<p && !done_k; ++u){
                            int rem_v2 = modp((i64)(rhs_uv - (i64)u*u%p * n1) * inv_n2, p);
                            int v0 = sqrt_tbl[rem_v2]; if (v0 < 0) continue;
                            int v_cands[2]={v0, modp(-v0, p)}; int nv=(v0==0)?1:2;
                            for(int vi=0; vi<nv && !done_k; ++vi){
                                int v=v_cands[vi];
                                int r2[5]; for(int t=0;t<5;++t) r2[t]=(r2_0[t]+u*e1[t]+v*e2[t])%p;
                                int alpha=modp(-v*n2,p), beta=modp(u*n1,p);
                                int w[5]; for(int t=0;t<5;++t) w[t]=modp(alpha*e1[t]+beta*e2[t],p);
                                int nw=(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]+w[3]*w[3]+w[4]*w[4])%p;
                                if(nw==0) continue;
                                int rhs_t2 = modp((i64)5*kv%p * inv2 % p * inv_tbl[nw], p);
                                int t0_v = sqrt_tbl[rhs_t2]; if (t0_v < 0) continue;
                                int t_cands[2]={t0_v, modp(-t0_v,p)}; int nt=(t0_v==0)?1:2;
                                for(int t=0;t<5;++t) r3_s[t]=modp(-(i64)(r0[t]+r1[t]+r2[t])*inv2,p);
                                for(int ti=0;ti<nt;++ti){
                                    int tv=t_cands[ti];
                                    int X[5][5];
                                    for(int c=0;c<5;++c){
                                        X[0][c]=r0[c]; X[1][c]=r1[c]; X[2][c]=r2[c];
                                        X[3][c]=(r3_s[c]+tv*w[c])%p; X[4][c]=modp(r3_s[c]-tv*w[c],p);
                                    }
                                    if (!full_check_fp(X, kv, p)) continue;
                                    auto cx = canon(X);
                                    if (seen_k.insert(cx).second && !is_in_deg(cx.data(), p)) {
                                        int Xm[5][5]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) Xm[r][c]=cx[r*5+c];
                                        if (jrank11_mod(Xm, p, inv_tbl) == 11) {
                                            k_samples[kv].push_back(cx);
                                            if ((int)k_samples[kv].size() >= target_smooth) { done_k = true; break; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    double sec = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "FAST p=" << p << " k0_tot=" << k0_pts.size() << " k0_out=" << k0_out << " k0_smooth=" << k0_smooth
         << " k=1_smooth=" << k_samples[1].size() << " k=" << g_nr << "_smooth=" << k_samples[g_nr].size()
         << " (" << sec << "s)\n" << flush;
    for (const auto& cx : k0_samples) { cout << "PT " << p; for(int t=0;t<25;++t) cout<<" "<<cx[t]; cout<<"\n"; }
    for (int kv : {1, g_nr}) for (const auto& cx : k_samples[kv]) { cout << "PT " << p; for(int t=0;t<25;++t) cout<<" "<<cx[t]; cout<<"\n"; }
    cout << flush;
}

int main(int argc, char** argv) {
    int n_lat, n_s5; cin >> n_lat >> n_s5;
    B14.resize(14); for(int a=0;a<14;++a) for(int k=0;k<25;++k) cin >> B14[a][k];
    LATINS.resize(n_lat); for(int i=0;i<n_lat;++i) for(int k=0;k<25;++k) cin >> LATINS[i][k];
    S5.resize(n_s5); for(int i=0;i<n_s5;++i) for(int j=0;j<5;++j) cin >> S5[i][j];
    int target_smooth = 15;
    vector<int> primes = {19, 23, 29};
    if (argc > 1) {
        primes.clear();
        for (int i = 1; i < argc; ++i) primes.push_back(atoi(argv[i]));
    }
    for (int p : primes) audit_prime(p, target_smooth);
    return 0;
}
