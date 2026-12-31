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

static vector<array<int, 25>> B14, LATINS;
static vector<array<int, 5>> S5;

static i128 det4_128(i128 M[4][4]) {
    i128 res = 0; int p[4] = {0,1,2,3};
    do {
        int inv = 0;
        for (int i=0;i<4;++i) for (int j=i+1;j<4;++j) if (p[i]>p[j]) ++inv;
        res += (inv%2==0 ? 1 : -1) * M[0][p[0]]*M[1][p[1]]*M[2][p[2]]*M[3][p[3]];
    } while (next_permutation(p, p+4));
    return res;
}

static i128 det_M_128(const i64 X[5][5]) {
    i128 M[4][4];
    for (int a=0;a<4;++a){ i128 acc=0; for(int b=0;b<4;++b){ acc += X[a][b] - X[a+1][b]; M[a][b]=acc; } }
    return det4_128(M);
}

static bool is_in_deg(const i64 Xf[25], i64 mod) {
    for (const auto& L : LATINS) {
        i64 sv[5]; bool sn[5]={0}; bool ok=true;
        for (int k=0;k<25;++k){ int s=L[k]; i64 v=((Xf[k]%mod)+mod)%mod; if(!sn[s]){sn[s]=1;sv[s]=v;}else if(sv[s]!=v){ok=0;break;} }
        if (ok) return true;
    }
    for (int px : {44, 75}) {
        const auto& pi = S5[px]; bool ok=true;
        for (int i=0;i<5&&ok;++i) for(int j=i+1;j<5;++j)
            if (((Xf[pi[i]*5+j]-Xf[pi[j]*5+i])%mod+mod)%mod != 0) { ok=0; break; }
        if (ok) return true;
    }
    return false;
}

static bool check_mod(const array<i64, 14>& u, i64 mod) {
    i64 Xf[25]={0};
    for (int a=0;a<14;++a) for(int k=0;k<25;++k) Xf[k] += u[a]*B14[a][k];
    for (int k=0;k<25;++k) Xf[k] = ((Xf[k]%mod)+mod)%mod;
    i64 s0=0; for (int t=0;t<5;++t) s0 = (s0 + Xf[LINES[0][t]]*Xf[LINES[0][t]]) % mod;
    for (int li=1;li<12;++li){
        i64 s=0; for(int t=0;t<5;++t) s = (s + Xf[LINES[li][t]]*Xf[LINES[li][t]]) % mod;
        if (s != s0) return false;
    }
    i64 X[5][5]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) X[r][c]=Xf[r*5+c];
    i64 kv=0; for(int r=0;r<5;++r) kv = (kv - X[r][0]*X[r][1]) % mod;
    if (kv < 0) kv += mod;
    for (int i=0;i<5;++i) for(int j=i+1;j<5;++j){
        i64 d=0; for(int r=0;r<5;++r) d=(d+X[r][i]*X[r][j])%mod;
        if ((d+kv)%mod != 0) return false;
    }
    if ((s0 - 4*kv) % mod != 0) return false;
    i64 dM = (i64)((det_M_128(X) % mod + mod) % mod);
    i64 tgt = (i64)(((-25 * (i128)kv * kv) % mod + mod) % mod);
    return dM == tgt;
}

static vector<array<i64, 14>> one_step_lifts(const array<i64, 14>& u, int k) {
    i64 mod_k = 1LL << k, mod_next = 1LL << (k + 1);
    vector<array<i64, 14>> out;
    i64 X0[25]={0};
    for(int a=0;a<14;++a) for(int t=0;t<25;++t) X0[t] += u[a]*B14[a][t];
    i64 s0=0; for(int t=0;t<5;++t) s0 = (s0 + X0[LINES[0][t]]*X0[LINES[0][t]]) % mod_next;
    for(int li=1;li<12;++li){
        i64 s=0; for(int t=0;t<5;++t) s=(s+X0[LINES[li][t]]*X0[LINES[li][t]])%mod_next;
        if(s!=s0) return out;
    }
    i64 X0m[5][5]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) X0m[r][c]=X0[r*5+c];
    i64 d01_0=0; for(int r=0;r<5;++r) d01_0 += X0m[r][0]*X0m[r][1];
    if ((s0 + 4*d01_0) % mod_next != 0) return out;

    uint32_t rows[10]={0}; int r_idx=0;
    for(int i=0;i<5;++i) for(int j=i+1;j<5;++j){
        if(i==0 && j==1) continue;
        i64 dij_0=0; for(int r=0;r<5;++r) dij_0 += X0m[r][i]*X0m[r][j];
        int rhs = (int)((((dij_0 - d01_0)/mod_k)%2 + 2)%2);
        uint32_t mask = rhs ? (1u<<14) : 0u;
        for(int a=0;a<14;++a){
            i64 c=0; for(int r=0;r<5;++r) c += X0m[r][i]*B14[a][r*5+j] + B14[a][r*5+i]*X0m[r][j] - X0m[r][0]*B14[a][r*5+1] - B14[a][r*5+0]*X0m[r][1];
            if(c & 1) mask |= (1u<<a);
        }
        rows[r_idx++] = mask;
    }
    i128 dM0 = det_M_128(X0m); i64 k0 = -d01_0;
    i128 val_det = dM0 + (i128)25*k0*k0;
    int rhs_det = (int)((((val_det/mod_k)%2 + 2)%2));
    uint32_t mask_det = rhs_det ? (1u<<14) : 0u;
    for(int a=0;a<14;++a){
        i64 X1m[5][5]; for(int r=0;r<5;++r) for(int c=0;c<5;++c) X1m[r][c]=X0m[r][c]+mod_k*B14[a][r*5+c];
        i128 dd = (det_M_128(X1m) - dM0)/mod_k;
        if (dd & 1) mask_det |= (1u<<a);
    }
    rows[r_idx++] = mask_det;

    int piv_col[10], rk=0;
    for(int c=0;c<14;++c){
        int piv=-1; for(int r=rk;r<10;++r) if((rows[r]>>c)&1){piv=r;break;}
        if(piv<0) continue;
        swap(rows[rk], rows[piv]);
        for(int r=0;r<10;++r) if(r!=rk && ((rows[r]>>c)&1)) rows[r] ^= rows[rk];
        piv_col[rk++] = c;
    }
    for(int r=rk;r<10;++r) if((rows[r]>>14)&1) return out;
    uint32_t is_piv=0; for(int r=0;r<rk;++r) is_piv |= (1u<<piv_col[r]);
    vector<int> fcs; for(int c=0;c<14;++c) if(!((is_piv>>c)&1)) fcs.push_back(c);
    int part[14]={0}; for(int r=0;r<rk;++r) part[piv_col[r]] = (rows[r]>>14)&1;
    vector<array<int,14>> basis;
    for(int fc:fcs){ array<int,14> v{}; v[fc]=1; for(int r=0;r<rk;++r) v[piv_col[r]]=(rows[r]>>fc)&1; basis.push_back(v); }
    int nb=(int)basis.size();
    for(int m=0;m<(1<<nb);++m){
        array<i64,14> unext;
        for(int t=0;t<14;++t){ int du=part[t]; for(int b=0;b<nb;++b) if((m>>b)&1) du^=basis[b][t]; unext[t]=(u[t]+mod_k*du)%mod_next; }
        if (check_mod(unext, mod_next)) out.push_back(unext);
    }
    return out;
}

int main() {
    int n_lat, n_s5; cin >> n_lat >> n_s5;
    B14.resize(14); for(int a=0;a<14;++a) for(int k=0;k<25;++k) cin >> B14[a][k];
    LATINS.resize(n_lat); for(int i=0;i<n_lat;++i) for(int k=0;k<25;++k) cin >> LATINS[i][k];
    S5.resize(n_s5); for(int i=0;i<n_s5;++i) for(int j=0;j<5;++j) cin >> S5[i][j];

    vector<array<i64, 14>> cur;
    for(int mask=1; mask<(1<<14); ++mask){
        array<i64,14> u{}; for(int i=0;i<14;++i) u[i]=(mask>>i)&1;
        if(check_mod(u, 2)) cur.push_back(u);
    }
    cout << "k=1 mod=2 total=" << cur.size() << "\n";
    for(int k=1; k<=2; ++k){
        vector<array<i64,14>> nx;
        for(const auto& u:cur){ auto v=one_step_lifts(u, k); nx.insert(nx.end(), v.begin(), v.end()); }
        cur.swap(nx);
    }
    cout << "k=3 mod=8 total=" << cur.size() << "\n";
    // Scan k=3 roots directly (like test_p2_dfs) up to k=16 looking for dist=25 outside witnesses in all 8 odd k mod 16!
    set<int> got_k16;
    for (size_t idx = 0; idx < cur.size() && got_k16.size() < 8; ++idx) {
        vector<pair<int, array<i64, 14>>> stk;
        stk.push_back({3, cur[idx]});
        int steps = 0;
        while (!stk.empty() && steps < 4000) {
            auto [k, u] = stk.back(); stk.pop_back(); ++steps;
            if (k == 16) {
                i64 Xf[25]={0}; for(int a=0;a<14;++a) for(int t=0;t<25;++t) Xf[t]+=u[a]*B14[a][t];
                if (!is_in_deg(Xf, 65536)) {
                    set<i64> vals; for(int t=0;t<25;++t) vals.insert(((Xf[t]%65536)+65536)%65536);
                    if ((int)vals.size() == 25) {
                        i64 d01=0; for(int r=0;r<5;++r) d01+=Xf[r*5+0]*Xf[r*5+1];
                        int k16 = (int)(((-d01)%16 + 16)%16);
                        if (got_k16.find(k16) == got_k16.end()) {
                            got_k16.insert(k16);
                            cout << "WITNESS_P2_K16 k16=" << k16 << " u16=[";
                            for(int a=0;a<14;++a) cout << u[a] << (a<13?",":"");
                            cout << "]\n" << flush;
                        }
                        break;
                    }
                }
                continue;
            }
            auto nx = one_step_lifts(u, k);
            if (nx.size() > 8) nx.resize(8);
            for (const auto& un : nx) stk.push_back({k+1, un});
        }
    }
    cout << "got_k16_count=" << got_k16.size() << "\n";
    return 0;
}
