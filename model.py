"""USTC: training-free hyperspectral anomaly detection on an NVIDIA GPU."""

import os

import cupy as cp
import numpy as np
from scipy.special import gammaincinv


def select_bands(cube, keep=64):
    """OPBS with a lazy Gram update. Only the pivot column and diagonal are needed."""
    d = cube.shape[2]
    # Variances and dot products are invariant to the common pixel traversal order.
    z = cp.asarray(cube).astype(cp.float64, order="K", copy=False)
    y = z.reshape(-1, d, order="F" if z.flags.f_contiguous else "C")
    k = int(cp.argmax(y.var(0)).item())
    G = (y.T @ y).get()
    h = np.diag(G).copy()
    L = np.empty((keep, d), dtype=np.float64)
    selected = [k]
    delta = 1e-9
    for j in range(keep - 1):
        v = G[:, k] - L[:j, k] @ L[:j]
        L[j] = v * (np.sqrt(max(0.0, h[k]) + 2 * delta) / (max(0.0, h[k]) + delta))
        h -= L[j] * L[j]
        h[k] = -np.inf
        k = int(h.argmax())
        selected.append(k)
    return sorted(selected)


def whiten(a):
    """PCA-whiten the columns of a NumPy matrix."""
    ev, u = np.linalg.eigh(np.cov(a, rowvar=False))
    return (a - a.mean(0)) @ (
        u / np.sqrt(np.maximum(ev, ev[-1] * 1e-12))[None, :]
    )  # every eigenvector divided by its eigenvalue's root


def boundary_kernels():
    """Four half-boundaries per scale, excluding the corners."""
    out = []
    for half in (2, 4, 6):
        ky, kx = np.mgrid[-half : half + 1, -half : half + 1]
        ring = (np.abs(ky) == half) ^ (np.abs(kx) == half)
        for side in (ky <= 0, ky >= 0, kx <= 0, kx >= 0):
            mask = ring & side
            out.append((half, mask.astype(np.float64) / mask.sum()))
    return out


KERNELS = boundary_kernels()


def taps():
    """Pack the twelve neighborhoods for the CUDA geometry kernel."""
    rows, cols, wgts, num = [], [], [], []
    for half, k in KERNELS:
        a, b = np.nonzero(k)
        rows.append(a - half)
        cols.append(b - half)
        wgts.append(k[a, b])
        num.append(len(a))
    tmax = max(num)
    pad = lambda v, d: np.array([list(x) + [0] * (tmax - len(x)) for x in v]).astype(d)
    return (
        cp.asarray(pad(rows, np.int16)),
        cp.asarray(pad(cols, np.int16)),
        cp.asarray(pad(wgts, np.float64)),
        cp.asarray(np.array(num, np.int32)),
        tmax,
        len(KERNELS),
    )


# USTM. All pixels with the same boundary clipping share the same
# spatial design matrix. The image-dependent fits are always recomputed.
_GEOM = cp.RawKernel(
    r"""__device__ __forceinline__ void eig3(double a00, double a01, double a02, double a11, double a12, double a22, double& e0, double& e2) {
  double th, t, c, s;                                 // the eigenvalues of a symmetric 3 x 3 by Jacobi rotations (ten sweeps)
  for (int sweep = 0; sweep < 10; ++sweep) {
    if (a01 != 0.0) { th = (a11 - a00) / (2.0 * a01); t = (th >= 0.0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1.0)); c = 1.0 / sqrt(t * t + 1.0); s = t * c;
      const double r02 = c * a02 - s * a12, r12 = s * a02 + c * a12; a00 = a00 - t * a01; a11 = a11 + t * a01; a02 = r02; a12 = r12; a01 = 0.0; }
    if (a02 != 0.0) { th = (a22 - a00) / (2.0 * a02); t = (th >= 0.0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1.0)); c = 1.0 / sqrt(t * t + 1.0); s = t * c;
      const double r01 = c * a01 - s * a12, r12 = s * a01 + c * a12; a00 = a00 - t * a02; a22 = a22 + t * a02; a01 = r01; a12 = r12; a02 = 0.0; }
    if (a12 != 0.0) { th = (a22 - a11) / (2.0 * a12); t = (th >= 0.0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1.0)); c = 1.0 / sqrt(t * t + 1.0); s = t * c;
      const double r01 = c * a01 - s * a02, r02 = s * a01 + c * a02; a11 = a11 - t * a12; a22 = a22 + t * a12; a01 = r01; a02 = r02; a12 = 0.0; }
  }
  e0 = fmin(a00, fmin(a11, a22)); e2 = fmax(a00, fmax(a11, a22));
}

extern "C" __global__ void geometry(
    int tmax, const short* ty, const short* tx, const double* tw, const int* nt, double* out){
  int id=blockDim.x*blockIdx.x+threadIdx.x;
  if(id>=12*169)return;
  int p=id/169, y0=(id%169)/13, x0=id%13, h=13, w=13;
  double* row=out+id*(10+2*tmax);
  const short* py = ty + p * tmax; const short* px = tx + p * tmax; const double* pw = tw + p * tmax; const int T = nt[p];
  double g00 = 0, g01 = 0, g02 = 0, g11 = 0, g12 = 0, g22 = 0, u00 = 0, u01 = 0, u02 = 0, u11 = 0, u12 = 0, u22 = 0, sup = 0, sup2 = 0;
  for (int t = 0; t < T; ++t) {                          // the normal equations of the plane and of the squared weights (a tap outside the image weighs 0)
    const int yy = y0 + py[t], xx = x0 + px[t];
    const double wt = (yy >= 0 && yy < h && xx >= 0 && xx < w) ? pw[t] : 0.0, by = py[t], bx = px[t];
    sup += wt; sup2 += wt * wt;
    const double a1 = wt * by, a2 = wt * bx;
    g00 += wt * 1.0; g01 += a1 * 1.0; g02 += a2 * 1.0; g11 += a1 * by; g12 += a1 * bx; g22 += a2 * bx;
    const double b0 = wt * wt, b1 = wt * a1, b2 = wt * a2;
    u00 += b0 * 1.0; u01 += b1 * 1.0; u02 += b2 * 1.0; u11 += b1 * by; u12 += b1 * bx; u22 += b2 * bx;
  }
  // Fall back to a constant model for degenerate neighborhoods.
  double ev0, ev2; eig3(g00, g01, g02, g11, g12, g22, ev0, ev2);
  const bool bad = ev0 <= fmax(ev2, 1e-15) * 1e-10;
  // Regularize the inverse only in the constant-model fallback.
  const double s = bad ? 1.0 : 0.0, m00 = g00 + s, m11 = g11 + s, m22 = g22 + s;
  const double det = m00 * (m11 * m22 - g12 * g12) - g01 * (g01 * m22 - g12 * g02) + g02 * (g01 * g12 - m11 * g02);
  const double i00 = (m11 * m22 - g12 * g12) / det, i01 = (g02 * g12 - g01 * m22) / det, i02 = (g01 * g12 - g02 * m11) / det;
  const double i11 = (m00 * m22 - g02 * g02) / det, i12 = (g02 * g01 - m00 * g12) / det, i22 = (m00 * m11 - g01 * g01) / det;
  const double trq = fmax(sup - ((i00 * u00 + i01 * u01 + i02 * u02) + (i01 * u01 + i11 * u11 + i12 * u12) + (i02 * u02 + i12 * u12 + i22 * u22)), 1e-15);
  const double supc = fmax(sup, 1e-300), trc = fmax(sup - sup2 / supc, 1e-15);

  row[0]=i00;row[1]=i01;row[2]=i02;row[3]=i11;row[4]=i12;row[5]=i22;
  row[6]=supc;row[7]=bad?trc:trq;row[8]=(double)bad;
  for(int t=0;t<T;t++){
    const double wt=pw[t],by=py[t],bx=px[t];
    const double k0 = i00 + i01 * by + i02 * bx, k1 = i01 + i11 * by + i12 * bx, k2 = i02 + i12 * by + i22 * bx;       // the plane's parameters from the taps
    const double lv = bad ? wt / supc : wt * (k0 * 1.0 + by * k1 + bx * k2), cf = wt * k0, rh = 1.0 / fmax(1.0 - lv, 1e-8);
    const bool ok = lv < 1.0 - 1e-8;
    const double coef = bad ? (wt / supc) * (wt / supc) : cf * cf;

    row[10+2*t]=coef;row[11+2*t]=ok?rh:0.;
  }
}
""",
    "geometry",
    options=("--fmad=false",),
)
_PRED = cp.RawKernel(
    r"""extern "C" __global__ void __launch_bounds__(128) predictors(
    const int n, const int h, const int w, const int c, const int tmax, const int npred, const double gain,
    const double* img, const double* bg, const short* ty, const short* tx, const double* tw, const int* nt, double* E, const double* geometry) {
  const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (wid >= npred * n) return;
  const int p = wid / n, i = wid - p * n;               // one warp:  one pixel and one predictor;  consecutive warps:  consecutive pixels
  const int y0 = i / w, x0 = i - y0 * w, c0 = lane, c1 = lane + 32;
  const bool two = c1 < c, one = c0 < c;
  const short* py = ty + p * tmax; const short* px = tx + p * tmax; const double* pw = tw + p * tmax; const int T = nt[p];

  int ykey=y0<6?y0:(y0>=h-6?13-h+y0:6);
  int xkey=x0<6?x0:(x0>=w-6?13-w+x0:6);
  const double* row=geometry+(p*169+ykey*13+xkey)*(10+2*tmax);
  const double i00=row[0],i01=row[1],i02=row[2],i11=row[3],i12=row[4],i22=row[5];
  const double supc=row[6],dof=row[7];const bool bad=row[8]!=0.;
  double s0 = 0, s1 = 0, t00 = 0, t01 = 0, t02 = 0, t10 = 0, t11 = 0, t12 = 0;          // a band:  the weighted squares, the weighted moments
  for (int t = 0; t < T; ++t) {
    const int yy = y0 + py[t], xx = x0 + px[t];
    if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
    const double wt = pw[t], by = py[t], bx = px[t];
    const double* xr = img + (size_t)(yy * w + xx) * c;
    const double xa = one ? wt * xr[c0] : 0.0, xb = two ? wt * xr[c1] : 0.0, x0v = one ? xr[c0] : 0.0, x1v = two ? xr[c1] : 0.0;
    s0 += xa * x0v; t00 += xa * 1.0; t01 += xa * by; t02 += xa * bx;
    s1 += xb * x1v; t10 += xb * 1.0; t11 += xb * by; t12 += xb * bx;
  }
  double f00, f01, f02, f10, f11, f12, r0, r1;
  if (bad) { f00 = t00 / supc; f01 = 0.0; f02 = 0.0; f10 = t10 / supc; f11 = 0.0; f12 = 0.0;
             r0 = fmax(s0 - t00 * f00, 0.0); r1 = fmax(s1 - t10 * f10, 0.0); }
  else { f00 = i00 * t00 + i01 * t01 + i02 * t02; f01 = i01 * t00 + i11 * t01 + i12 * t02; f02 = i02 * t00 + i12 * t01 + i22 * t02;
         f10 = i00 * t10 + i01 * t11 + i02 * t12; f11 = i01 * t10 + i11 * t11 + i12 * t12; f12 = i02 * t10 + i12 * t11 + i22 * t12;
         r0 = fmax(s0 - (t00 * f00 + t01 * f01 + t02 * f02), 0.0); r1 = fmax(s1 - (t10 * f10 + t11 * f11 + t12 * f12), 0.0); }
  const double bg0 = one ? bg[c0] : 0.0, bg1 = two ? bg[c1] : 0.0;
  const double den0 = 0.9 * (r0 / dof) + 0.1 * bg0 + 1e-8, den1 = two ? (0.9 * (r1 / dof) + 0.1 * bg1 + 1e-8) : 0.0;
  double h0 = 0, h1 = 0;                                // the centre's prediction variance from the taps' deleted residuals
  for (int t = 0; t < T; ++t) {
    const int yy = y0 + py[t], xx = x0 + px[t];
    if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
    const double wt = pw[t], by = py[t], bx = px[t];

    const double coef=row[10+2*t],rh=row[11+2*t];
    const bool ok=rh!=0.;
    const double* xr = img + (size_t)(yy * w + xx) * c;
    const double xa = one ? xr[c0] : 0.0, xb = two ? xr[c1] : 0.0;
    const double dl0 = (bad ? xa - f00 : xa - (f00 * 1.0 + f01 * by + f02 * bx)) * rh, dl1 = (bad ? xb - f10 : xb - (f10 * 1.0 + f11 * by + f12 * bx)) * rh;
    h0 += coef * (ok ? 0.9 * dl0 * dl0 + 0.1 * bg0 + 1e-8 : den0); h1 += coef * (ok ? 0.9 * dl1 * dl1 + 0.1 * bg1 + 1e-8 : den1);
  }
  const double* xc = img + (size_t)i * c;
  const double a0 = one ? xc[c0] : 0.0, a1 = two ? xc[c1] : 0.0;
  double e = one ? (a0 - f00) * (a0 - f00) / (den0 + gain * h0) : 0.0;
  e += two ? (a1 - f10) * (a1 - f10) / (den1 + gain * h1) : 0.0;
  for (int o = 16; o > 0; o >>= 1) e += __shfl_down_sync(0xffffffffu, e, o);
  if (lane == 0) E[(size_t)p * n + i] = e;
}
""",
    "predictors",
    options=("--fmad=false",),
)

_HASC = cp.RawKernel(
    r"""
__device__ double warp_sum(double x){
    for(int d=16; d>0; d>>=1) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}
extern "C" __global__ void hasc(int h, int w, const double* x, const bool* pool,
                         const short2* off, double med, double* dst){
    const int i=blockIdx.x, t=threadIdx.x, lane=t%32, warp=t/32;
    const int y=i/w, z=i%w;
    __shared__ int ids[329], cnt[3];
    __shared__ double a[64], ab[64], wt[64], energy[256], e0;
    if(t<3) cnt[t]=0;
    __syncthreads();
    for(int p=t;p<329;p+=256){
        short2 q=off[p]; int u=y+q.x, v=z+q.y;
        int j=(u>=0 && u<h && v>=0 && v<w)? u*w+v : -1;
        ids[p]=j;
        if(p!=112 && j>=0 && (p>=113 || pool[j])) atomicAdd(cnt+(p<24?0:p<112?1:2),1);
    }
    __syncthreads();
    if(t<128){
        const int ring=t/64,b=t%64, beg=ring?24:0, end=ring?112:24;
        double m=0, var=0;int n=0;
        for(int k=beg;k<end;k++){
            int j=ids[k];
            if(j>=0 && (cnt[ring]<4 || pool[j])){m+=x[j*64+b];n++;}
        }
        m/=n;
        for(int k=beg;k<end;k++){
            int j=ids[k];
            if(j>=0 && (cnt[ring]<4 || pool[j])){
                double r=x[j*64+b]-m;var+=r*r;
            }
        }
        if(ring) ab[b]=m; else a[b]=m;
        energy[t]=var/max(n-1,1);
    }
    __syncthreads();
    if(t<64){ab[t]-=a[t]; wt[t]=1./(.5*(energy[t]+energy[t+64])+1.e-8);}
    __syncthreads();
    double den=warp_sum(ab[lane]*ab[lane]*wt[lane]+ab[lane+32]*ab[lane+32]*wt[lane+32]);
    energy[t]=1.e300;
    __syncthreads();
    for(int p=warp;p<217;p+=8){
        int j=ids[112+p];
        if(j<0)continue;
        double u=x[j*64+lane]-a[lane],v=x[j*64+lane+32]-a[lane+32];
        double num=warp_sum(u*wt[lane]*ab[lane]+v*wt[lane+32]*ab[lane+32]);
        double f=fmax(0.,fmin(1.,num/fmax(den,1.e-12)));
        u-=f*ab[lane];v-=f*ab[lane+32];
        double e=warp_sum(u*u*wt[lane]+v*v*wt[lane+32]);
        if(!lane){if(!p)e0=e;else energy[p-1]=e;}
    }
    __syncthreads();
    // The lower median among the valid held-out energies only.
    for(int k=2;k<=256;k*=2)
        for(int d=k/2;d;d/=2){
            int j=t^d;
            if(t<j && ((energy[t]>energy[j])!=bool(t&k))){
                double s=energy[t];energy[t]=energy[j];energy[j]=s;
            }
            __syncthreads();
        }
    if(!t){
        double scale=cnt[2]<8?1.:fmax(1.e-8,energy[(cnt[2]-1)/2]/med);
        dst[i]=e0/(.5+.5*scale);
    }
}
""",
    "hasc",
)


def ring_score(raw, h, w, pool):
    """HASC: calibrate near/far reconstruction with samples outside both rings."""
    def offsets(lo, hi):
        return [
            (dy, dx)
            for dy in range(-hi, hi + 1)
            for dx in range(-hi, hi + 1)
            if lo <= max(abs(dy), abs(dx)) <= hi
        ]

    off = cp.asarray(np.array(offsets(1, 2) + offsets(5, 6) + [(0, 0)] + offsets(8, 10), np.int16))
    x = cp.asarray(raw)
    x = x / cp.maximum(cp.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    z = cp.ascontiguousarray(x / cp.maximum(x.std(0), 1e-12))
    e = cp.empty(h * w, cp.float64)
    _HASC((h * w,), (256,), (h, w, z, cp.asarray(pool), off, float(2 * gammaincinv(32, 0.5)), e))
    return e


_RETR = cp.RawKernel(
    r"""
extern "C" __global__ void __launch_bounds__(256) retriev(
    const int k2, const int k, const int unusedD, const int unusedN, const double* emb, const int* ids, int* out) {
  constexpr int D=32, N=1024; extern __shared__ double sd[];                        // the candidates' squared distances and places, sorted by a bitonic network
  int* si = (int*)(sd + N);
  const int i = blockIdx.x, tid = threadIdx.x, per = N / 256; const double* a = emb + (size_t)i * D;
  double t[32];  // Pairwise reduction of the 32 squared differences.
  for (int j = tid; j < k2; j += 256) {
    const double* b = emb + (size_t)ids[(size_t)i * k2 + j] * D;
    for (int d = 0; d < D; ++d) { const double v = a[d] - b[d]; t[d] = v * v; }
    for (int off = 1; off < D; off <<= 1) for (int d = 0; d < D; d += off << 1) t[d] += t[d + off];
    sd[j] = t[0]; si[j] = j;
  }
  const double inf = __longlong_as_double(0x7ff0000000000000LL);
  for (int j = k2 + tid; j < N; j += 256) { sd[j] = inf; si[j] = -1; }
  __syncthreads();
  for (int size = 2; size <= N; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      __syncthreads();
      for (int t = 0; t < per; ++t) {
        const int j = tid * per + t, l = j ^ stride;
        if (l > j) {
          const bool up = (j & size) == 0;
          const bool sw = up ? (sd[j] > sd[l] || (sd[j] == sd[l] && si[j] > si[l])) : (sd[j] < sd[l] || (sd[j] == sd[l] && si[j] < si[l]));
          if (sw) { const double vd = sd[j]; sd[j] = sd[l]; sd[l] = vd; const int vi = si[j]; si[j] = si[l]; si[l] = vi; }
        }
      }
    }
  __syncthreads();
  for (int j = tid; j < k; j += 256) out[(size_t)i * k + j] = ids[(size_t)i * k2 + si[j]];
}
""",
    "retriev",
    options=("--fmad=false",),
)


# Enumerate by squared distance, breaking ties in raster order.
_POOL = cp.RawKernel(
    r"""
extern "C" __global__ void nearest(int h,int w,const int2* off,int nOff,
             const bool* pool, int* ids, int* fail){
    const int i=blockIdx.x, y=i/w, x=i%w, t=threadIdx.x, l=t%32;
    __shared__ int base[9];
    for(int a=0, taken=0;a<nOff;a+=256){
        int2 d=off[min(nOff-1,a+t)];
        int r=y+d.x, c=x+d.y, j=r*w+c;
        bool ok=(a+t<nOff && r>=0 && r<h && c>=0 && c<w && pool[j]);
        unsigned mask=__ballot_sync(0xffffffff,ok);
        if(!l)base[t/32+1]=__popc(mask);
        __syncthreads();
        if(t==0){
            base[0]=taken;
            for(int k=1;k<=8;k++)base[k]+=base[k-1];
        }
        __syncthreads();
        int p=base[t/32]+__popc(mask & ((1u<<l)-1u));
        if(ok && p<768)ids[i*768+p]=j;
        taken=base[8];__syncthreads();
        if(taken>=768)return;
    }
    if(!t)*fail=1;
}
""",
    "nearest",
)


def search_offsets(h, w):
    radius = min(max(h, w) * 2, int(np.ceil(np.sqrt((768 + 49 + 0.05 * h * w) * 4 / np.pi))) + 3)
    if min(h, w) <= radius:
        radius = h + w
    a, b = min(radius + 1, h), min(radius + 1, w)
    y, x = np.mgrid[1 - a : a, 1 - b : b]
    ok = (np.maximum(abs(y), abs(x)) > 3) & (x * x + y * y <= radius**2)
    xy = np.stack((y[ok], x[ok]), axis=1).astype(np.int32)
    return cp.asarray(xy[np.argsort((xy * xy).sum(1), kind="stable")])


def retrieve(h, w, off, pool, emb):
    n = h * w
    ids = cp.empty((n, 768), dtype=cp.int32)
    failed = cp.zeros(1, dtype=cp.int32)
    _POOL((n,), (256,), (h, w, off, len(off), cp.asarray(pool), ids, failed))
    if failed.item():
        full = search_offsets_full(h, w)
        failed.fill(0)
        _POOL((n,), (256,), (h, w, full, len(full), cp.asarray(pool), ids, failed))
        if failed.item():
            raise ValueError("Fewer than 768 background candidates")
    refs = cp.empty((n, 256), dtype=cp.int32)
    _RETR((n,), (256,), (768, 256, 32, 1024, emb, ids, refs), shared_mem=12288)
    return refs


# Reference statistics, shrinkage, outlier trimming and the two solves.
# All arithmetic is double. One block owns all data of one query pixel.
_SOLVE = cp.RawKernel(
    r"""
__device__ __forceinline__ double sum32(double x){
    for(int d=16;d;d>>=1)x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}
__device__ __forceinline__ void chol(double* C, double* L,int n,int t){
    int b=t%32;
    double reg=.1*sum32(C[b*32+b])/(32.*(n-1))+1.e-8;
    for(int j=t;j<1024;j+=256)
        L[j]=C[j]*(.9/(n-1))+((j/32==b)?reg:0.);
    __syncthreads();
    for(int k=0;k<32;k++){
        if(t<32){
            double inv=(t==k)?rsqrt(L[k*32+k]):0.;
            inv=__shfl_sync(0xffffffff,inv,k);
            if(t>=k)L[k*32+t]=t==k?inv:L[k*32+t]*inv;
        }
        __syncthreads();
        #pragma unroll
        for(int j=t;j<1024;j+=256){
            int r=j/32;
            if(r>k && b>=r)L[j]-=L[k*32+r]*L[k*32+b];
        }
        __syncthreads();
    }
}
__device__ __forceinline__ double norm2(const double* L,const double* x){
    double v[32],sum=0;
    #pragma unroll
    for(int r=0;r<32;r++){
        double a=x[r];
        #pragma unroll
        for(int k=0;k<r;k++)a-=L[k*32+r]*v[k];
        v[r]=a*L[r*32+r];
        sum+=v[r]*v[r];
    }
    return sum;
}
extern "C" __global__ void __launch_bounds__(256,1) fit(const double* a,const int* refs,double* out){
    const int i=blockIdx.x,t=threadIdx.x,b=t%32,w=t/32;
    extern __shared__ double D[];
    double *C=D+256*33,*L=C+1024,*tmp=L+1024;
    __shared__ int gone[16],nDrop;
    __shared__ double mu[32],su[32];
    double total=0.;
    for(int j=w;j<256;j+=8){
        double v=a[refs[i*256+j]*32+b];
        D[j*33+b]=v;
        total+=v;
    }
    tmp[t]=total;
    __syncthreads();
    if(t<32){
        double s=0.;
        for(int k=0;k<8;k++)s+=tmp[k*32+t];
        mu[t]=s/256.;
    }
    __syncthreads();
    for(int j=w;j<256;j+=8)D[j*33+b]-=mu[b];
    __syncthreads();
    // Four entries of the scatter matrix per thread.
    int r=t/16,c=t%16;
    double a0=0.,a1=0.,a2=0.,a3=0.;
    #pragma unroll 8
    for(int j=0;j<256;j++){
        double p=D[j*33+r],q=D[j*33+r+16],v=D[j*33+c],u=D[j*33+c+16];
        a0+=p*v; a1+=p*u; a2+=q*v; a3+=q*u;
    }
    C[r*32+c]=a0; C[r*32+c+16]=a1; C[(r+16)*32+c]=a2; C[(r+16)*32+c+16]=a3;
    __syncthreads();
    chol(C,L,256,t);
    double e=norm2(L,D+t*33);
    tmp[t]=e;
    if(!t)nDrop=0;
    __syncthreads();
    // 0.95*(256-1)=242.25. Keep ties at the lower order statistic.
    int smaller=0;
    #pragma unroll 8
    for(int j=0;j<256;j++)smaller+=int(tmp[j]<e);
    if(smaller>=243)gone[atomicAdd(&nDrop,1)]=t;
    __syncthreads();
    if(!t){
        for(int j=1;j<nDrop;j++){
            int t0=gone[j],k=j;
            while(k>0 && gone[k-1]>t0){gone[k]=gone[k-1];--k;}
            gone[k]=t0;
        }
    }
    __syncthreads();
    int m=256-nDrop;
    if(t<32){
        double s=0.;
        for(int j=0;j<nDrop;j++)s+=D[gone[j]*33+t];
        su[t]=s;
        mu[t]=a[i*32+t]-mu[t]+s/m;
    }
    __syncthreads();
    // Exact re-centering after removal, with a rank downdate instead of another 256-sample product.
    for(int j=t;j<1024;j+=256){
        int r=j/32;
        double v=C[j];
        for(int k=0;k<nDrop;k++){
            int z=gone[k]*33;v-=D[z+r]*D[z+b];
        }
        C[j]=v-su[r]*su[b]/m;
    }
    __syncthreads();
    chol(C,L,m,t);
    if(!t)out[i]=norm2(L,mu);
}
""",
    "fit",
)


def robust(a, refs):
    e = cp.empty(len(a), dtype=cp.float64)
    smem = (33 * 256 + 2048 + 256) * 8
    if _SOLVE.max_dynamic_shared_size_bytes < smem:
        _SOLVE.max_dynamic_shared_size_bytes = smem
    _SOLVE((len(a),), (256,), (a, refs, e), shared_mem=smem)
    return e


_KNN = cp.RawKernel(
    r"""
extern "C" __global__ void knn_stable(const int n, const int c, const int k, const double* e, long long* out) {
  int i = blockDim.x * blockIdx.x + threadIdx.x; if (i >= n) return;
  double best[32]; int idx[32], m = 0;
  const double* xi = e + (size_t)i * c;
  for (int j = 0; j < n; ++j) {
    const double* xj = e + (size_t)j * c; double d = 0.0;
    for (int q = 0; q < c; ++q) { double v = xi[q] - xj[q]; d += v * v; }
    if (m == k && !(d < best[k - 1])) continue;
    int p = m; while (p > 0 && best[p - 1] > d) --p;
    if (m < k) ++m;
    for (int s2 = m - 1; s2 > p; --s2) { best[s2] = best[s2 - 1]; idx[s2] = idx[s2 - 1]; }
    best[p] = d; idx[p] = j;
  }
  for (int s2 = 1; s2 < k; ++s2) out[(size_t)i * (k - 1) + s2 - 1] = idx[s2];
}
""",
    "knn_stable",
    options=("--fmad=false",),
)

_STEP = cp.RawKernel(
    r"""
extern "C" __global__ void fista_step(const int n, const double2* zb, const double* x,
  const double* f,const double* diff,const double* tt,const double* scale,
  const double* degree,const double* adegree,const double* lower,const double* penalty,
  const int* ptr,const double* e,const double* lo,const double* hi,const double* rsc, double* xo, double2* yo){
  extern __shared__ double sm[];
  int i=blockDim.x*blockIdx.x+threadIdx.x,tid=threadIdx.x,q=i<n?i:0;
  double t=zb[n].x,nt=(1+sqrt(1+(4*t)*t))/2;
  if(tid==0)sm[0]=(t-1)/nt;
  double u=zb[q].x,az=zb[q].y,alpha=az*rsc[q],res=u-tt[q]-alpha*diff[q],su=0,sa=0;
  for(int j=ptr[q],je=ptr[q+1];j<je;++j){const double* er=e+4*j;double2 zn=zb[(int)er[0]];su+=er[1]*zn.x;sa+=er[2]*zn.y;}
  __syncthreads();
  if(i>=n)return;
  double mf=sm[0],rl=rsc[n];
  double g0=f[i]*res+degree[i]*u-su+penalty[i]*fmin(u-lower[i],0.0);
  double g1=(-f[i]*res*diff[i]+adegree[i]*alpha-sa)*rsc[i];
  double n0=fmin(hi[i],fmax(lo[i],u-g0*rl)),n1=fmin(hi[n+i],fmax(lo[n+i],az-g1*rl));
  double y0=n0+mf*(n0-x[i]),y1=n1+mf*(n1-x[n+i]);
  xo[i]=n0;xo[n+i]=n1;yo[i]=make_double2(y0,y1);
  if(i==0)yo[n]=make_double2(nt,0.0);
}""",
    "fista_step",
    options=("--fmad=false",),
)

_RES = cp.RawKernel(
    r"""
extern "C" __global__ void fista_residual(const int n, const double* x,
  const double* f,const double* diff,const double* tt,const double* scale,
  const double* degree,const double* adegree,const double* lower,const double* penalty,
  const int* ptr,const double* e,const double* lo,const double* hi, double* out){
  extern __shared__ double sm[];int t=threadIdx.x,nt=blockDim.x;
  int i=blockDim.x*blockIdx.x+t;double m=0;
  if(i<n){
    double u=x[i],az=x[n+i],alpha=az/scale[i],res=u-tt[i]-alpha*diff[i],su=0,sa=0;
    for(int j=ptr[i],je=ptr[i+1];j<je;++j){const double* er=e+4*j;int k=(int)er[0];su+=er[1]*x[k];sa+=er[2]*x[n+k];}
    double g0=f[i]*res+degree[i]*u-su+penalty[i]*fmin(u-lower[i],0.0);
    double g1=(-f[i]*res*diff[i]+adegree[i]*alpha-sa)/scale[i];
    double c0=x[i]-g0,c1=az-g1;
    c0=(c0!=c0)?c0:fmin(hi[i],fmax(lo[i],c0));c1=(c1!=c1)?c1:fmin(hi[n+i],fmax(lo[n+i],c1));
    m=fmax(fabs(x[i]-c0),fabs(x[n+i]-c1));
  }
  sm[t]=m;__syncthreads();
  for(int st=nt/2;st>0;st>>=1){if(t<st&&sm[t+st]>sm[t])sm[t]=sm[t+st];__syncthreads();}
  if(t==0&&sm[0]>0)atomicMax((unsigned long long*)out,__double_as_longlong(sm[0]));
}""",
    "fista_residual",
    options=("--fmad=false",),
)


# Certified shortlist: 9 bucket minima bound the global 9th distance from above.
# Every candidate within the roundoff guard is compared in double precision.
_SHORT = cp.RawKernel(
    r"""
extern "C" __global__ void shortlist(int n, int start, int d, const float* dot,
        const float* nr, const double* x, long long* out, int* overflow){
    const int i=start+blockIdx.x, t=threadIdx.x;
    const float* v=dot+blockIdx.x*n;
    __shared__ double dist[256];
    __shared__ int ids[256],count;
    float best=1.e20f;
    for(int j=t;j<n;j+=256)best=fminf(best,nr[j]-2.f*v[j]);
    dist[t]=best;
    if(!t)count=0;
    __syncthreads();
    for(int k=2;k<=256;k*=2)
        for(int s=k/2;s;s/=2){
            int j=t^s;
            if(t<j && ((dist[t]>dist[j])!=bool(t&k))){
                double q=dist[t];dist[t]=dist[j];dist[j]=q;
            }
            __syncthreads();
        }
    double bound=dist[8]+1.e-4;
    __syncthreads();
    for(int j=t;j<n;j+=256){
        if(nr[j]-2.f*v[j]<=bound){
            int k=atomicAdd(&count,1);
            if(k<256)ids[k]=j;
        }
    }
    __syncthreads();
    if(count>256 || count<9){if(!t) *overflow=1;return;}
    for(int k=t/32;k<count;k+=8){
        int j=ids[k];
        double sum=0.;
        for(int b=t%32;b<d;b+=32){
            double dv=x[i*d+b]-x[j*d+b];sum+=dv*dv;
        }
        for(int s=16;s>0;s/=2)sum+=__shfl_down_sync(0xffffffff,sum,s);
        if(!(t%32))dist[k]=sum;
    }
    __syncthreads();
    if(t<count){
        double v=dist[t];int j=ids[t],pos=0;
        for(int k=0;k<count;k++)pos+=dist[k]<v || (dist[k]==v && ids[k]<j);
        if(pos>0 && pos<9)out[i*8+pos-1]=j;
    }
}
""",
    "shortlist",
    options=("--fmad=false",),
)


def neighbors8(embedding):
    n, d = embedding.shape
    nn = cp.empty((n, 8), dtype=cp.int64)
    # Entries are unit-normalized. For d<=128 ordinary fp32 dot products
    # give <=2e-5 absolute error in ||y||^2 - 2*x.y; allow 1e-4 for both rows.
    # A dense shortlist or an explicit CuPy TF32 request uses exhaustive FP64.
    fallback = d > 128 or os.environ.get("CUPY_TF32", "0") != "0"
    if not fallback:
        x = embedding.astype(cp.float32)
        norms = cp.sum(embedding**2, axis=1).astype(cp.float32)
        overflow = cp.zeros(1, cp.int32)
        chunk = max(1, min(1024, 6500000 // n))
        for a in range(0, n, chunk):
            dots = x[a : a + chunk] @ x.T
            _SHORT((len(dots),), (256,), (n, a, d, dots, norms, embedding, nn, overflow))
            del dots
        fallback = overflow.item()
    if fallback:
        _KNN(((n + 63) // 64,), (64,), (n, d, 9, embedding, nn))
    return nn


def nonlocal_edges(coord):
    embedding = cp.ascontiguousarray(coord)
    embedding /= cp.maximum(cp.linalg.norm(embedding, axis=1, keepdims=True), 1e-12)
    n = len(embedding)
    nn = neighbors8(embedding)
    src = cp.repeat(cp.arange(n), 8)
    dst = nn.ravel()
    lo, hi = cp.minimum(src, dst), cp.maximum(src, dst)
    ids = cp.unique((lo * n + hi)[lo != hi])
    ki, kj = ids // n, ids % n
    squared = cp.concatenate(
        [
            ((embedding[ki[a : a + 8192]] - embedding[kj[a : a + 8192]]) ** 2).sum(1)
            for a in range(0, len(ids), 8192)
        ]
    )
    weights = cp.exp(-squared / max(float(cp.median(squared)), 1e-12))
    good = weights > 0
    return ids[good], weights[good]


def spatial_grid(h, w):
    grid = cp.arange(h * w).reshape(h, w)
    ids = []
    weights = []
    for dy, dx in [(0, 1), (1, -1), (1, 0), (1, 1)]:
        a = grid[: h - dy, max(0, -dx) : min(w, w - dx)].ravel()
        b = grid[dy:, max(0, dx) : min(w, w + dx)].ravel()
        ids.append(a * (h * w) + b)
        weights.append(cp.full(len(a), cp.exp(-(dy * dy + dx * dx) / 2)))
    return cp.concatenate(ids), cp.concatenate(weights)


def lag_embedding(x):
    """Return the continuity-weighted embedding and the first eight PCA components."""
    h, w, c = x.shape
    z = x.reshape(-1, c)
    z = (z - z.mean(0)) / cp.maximum(z.std(0), 1e-12)
    vals, U = cp.linalg.eigh(z.T @ z / len(z))
    vals = vals[::-1].clip(1e-10)
    Q = z @ U[:, ::-1]
    noise = (
        cp.diff(Q.reshape(h, w, c), axis=0).var(axis=(0, 1))
        + cp.diff(Q.reshape(h, w, c), axis=1).var(axis=(0, 1))
    ) / 4
    s = (1 - noise / vals).clip(0, 1)
    white = Q / cp.sqrt(vals)
    Y = white.reshape(h, w, c)
    s2 = (
        1 - ((Y[2:] - Y[:-2]) ** 2).mean((0, 1)) / 4 - ((Y[:, 2:] - Y[:, :-2]) ** 2).mean((0, 1)) / 4
    ).clip(0, 1)
    m = s * cp.sqrt(s2)
    m[vals < 1.0e-9] = 0

    def unit(a):
        return a / cp.maximum(cp.linalg.norm(a, axis=1, keepdims=True), 1e-12)

    raw = unit(Q * m)
    lag = unit(white * m)
    return cp.column_stack([lag, raw]), cp.ascontiguousarray(Q[:, :8][:, ::-1])


def build(fields, shape):
    h, w = shape[:2]
    n = h * w
    keys = ("grid", "raw", "lag")
    ids = cp.unique(cp.concatenate([cp.asarray(fields[k + "_ids"]) for k in keys]))
    i, j = ids // n, ids % n

    def degree(v):
        return cp.bincount(i, weights=v, minlength=n) + cp.bincount(j, weights=v, minlength=n)

    def base(k):
        a = cp.zeros(len(ids))
        a[cp.searchsorted(ids, cp.asarray(fields[k + "_ids"]))] = cp.asarray(fields[k + "_w"])
        return a

    grid, raw, lag = map(base, keys)
    g = dict(ei=i, ej=j, wg=grid, wn0=raw, wsum=float(grid.sum()), local_degree=degree(grid))
    return g, raw, lag, degree


def joint_decision(h, w, r, t, g):
    """EPJD: optimize scores and mixing weights with soft evidence protection."""
    n = h * w
    ei, ej = g["ei"], g["ej"]
    ew = g["wg"] + g["wn0"] * (2.0 * g["wsum"] / max(float(g["wn0"].sum()), 1e-12))
    order = cp.argsort(cp.concatenate([ei, ej]) * n + cp.concatenate([ej, ei]), kind="stable")
    rs = cp.concatenate([ei, ej])[order]
    indices = cp.concatenate([ej, ei])[order].astype(cp.int32)
    data = cp.concatenate([ew, ew])[order]
    indptr = cp.concatenate(
        [cp.zeros(1, dtype=cp.int64), cp.cumsum(cp.bincount(rs, minlength=n))]
    ).astype(cp.int32)
    degree = cp.bincount(rs, weights=data, minlength=n)
    rr = r.ravel()
    tt = t.ravel()
    diff = rr - tt
    lower = cp.minimum(rr, tt)
    f = 0.25 * g["local_degree"]
    expected = f * (degree.sum() / max(float(f.sum()), 1e-300))
    penalty_mass = cp.minimum(degree, expected)
    gamma = max(float(cp.mean(diff * diff)), 1e-12)
    alpha = ew * cp.abs(diff[ei] * diff[ej])
    total = float(alpha.sum())
    alpha = alpha * (gamma * float(ew.sum()) / total) if total > 1e-12 else gamma * ew
    alpha = cp.concatenate([alpha, alpha])[order]
    alpha_degree = cp.bincount(rs, weights=alpha, minlength=n)
    scale = cp.sqrt(cp.maximum(f * diff * diff + alpha_degree, 1e-12))
    cross = cp.abs(f * diff / scale)
    L = float(
        cp.maximum(
            (f + 2 * degree + cross + penalty_mass).max(),
            (
                (f * diff * diff + alpha_degree) / (scale * scale)
                + cp.bincount(rs, weights=alpha / scale[indices], minlength=n) / scale
                + cross
            ).max(),
        )
    )
    x = cp.r_[0.5 * (rr + tt), 0.5 * scale]
    lo = cp.zeros(2 * n)
    hi = cp.r_[cp.full(n, cp.inf), scale]
    edge = cp.empty((indices.size, 4))
    edge[:, 0] = indices
    edge[:, 1] = data
    edge[:, 2] = alpha / scale[indices]
    deg_u = degree
    recip = cp.concatenate([1.0 / scale, cp.asarray([1.0 / L])])
    check = cp.empty(1)
    blk = ((n + 127) // 128,)
    ys = [cp.empty((n + 1, 2)), cp.empty((n + 1, 2))]
    state = [0]
    ys[0][:n, 0] = x[:n]
    ys[0][:n, 1] = x[n:]
    ys[0][n] = cp.asarray([1.0, 0.0])

    def step():
        _STEP(
            blk,
            (128,),
            (
                n,
                ys[state[0]],
                x,
                f,
                diff,
                tt,
                scale,
                deg_u,
                alpha_degree,
                lower,
                penalty_mass,
                indptr,
                edge,
                lo,
                hi,
                recip,
                x,
                ys[1 - state[0]],
            ),
            shared_mem=8,
        )
        state[0] = 1 - state[0]

    def residual():
        check.fill(0.0)
        _RES(
            blk,
            (128,),
            (
                n,
                x,
                f,
                diff,
                tt,
                scale,
                deg_u,
                alpha_degree,
                lower,
                penalty_mass,
                indptr,
                edge,
                lo,
                hi,
                check,
            ),
            shared_mem=128 * 8,
        )

    for _ in range(3):
        step()
    cp.cuda.Stream.null.synchronize()
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        stream.begin_capture()
        for _ in range(50):
            step()
        residual()
        captured = stream.end_capture()
    stream.synchronize()
    for block in range(4800):
        if block and (block * 50) % 500 == 0:
            ys[state[0]][:n, 0] = x[:n]
            ys[state[0]][:n, 1] = x[n:]
            ys[state[0]][n, 0] = 1.0
            cp.cuda.Stream.null.synchronize()
        captured.launch(stream)
        stream.synchronize()
        if float(check[0]) < 1e-7:
            return x[:n].reshape(h, w)
    raise RuntimeError("graph solver did not converge")


# Evaluate the 24 score maps together. Stable mid-ranks, with no jitter for ties.
_RANK = cp.RawKernel(
    r"""
extern "C" __global__ void rankmaps(int rows, int n,const double* values,const long long* order,
                                   const double* lut,double* out){
    int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j>=rows*n)return;
    int r=j/n, pos=r*n+order[j];
    double v=values[pos]; int a=j,b=j;
    if((j>r*n && values[r*n+order[j-1]]==v) ||
       (j+1<(r+1)*n && values[r*n+order[j+1]]==v)){
        int lo=r*n,hi=j;
        while(lo<hi){int m=(lo+hi)/2;if(values[r*n+order[m]]<v)lo=m+1;else hi=m;}
        a=lo; lo=j;hi=(r+1)*n;
        while(lo<hi){int m=(lo+hi)/2;if(values[r*n+order[m]]<=v)lo=m+1;else hi=m;}
        b=lo-1;
    }
    out[pos]=lut[a+b+1-2*r*n];
}
""",
    "rankmaps",
)


def trend(h, w, flat, white, lut):
    ty, tx, tw, nt, tmax, npr = taps()
    n = h * w
    geometry = cp.empty((npr * 169, 10 + 2 * tmax), cp.float64)
    _GEOM(((npr * 169 + 127) // 128,), (128,), (tmax, ty, tx, tw, nt, geometry))
    e = cp.empty((24, n), dtype=cp.float64)
    for j, image in enumerate((flat, white)):
        var = image.var(0, ddof=1)
        _PRED(
            ((npr * n + 3) // 4,),
            (128,),
            (
                n,
                h,
                w,
                64,
                tmax,
                npr,
                8.0,
                cp.asarray(image),
                cp.asarray(var),
                ty,
                tx,
                tw,
                nt,
                e[j * npr :],
                geometry,
            ),
        )
    out = rank_value(e, lut)
    p = out[0].copy()
    for j in range(1, 24):
        p += out[j]
    return p / 24


def rank_value(e, lut):
    """Mid-rank lookup, including ties."""
    n = e.shape[-1]
    order = cp.argsort(e, axis=-1)
    if order.dtype != cp.int64:
        order = order.astype(cp.int64)
    out = cp.empty_like(e)
    _RANK(((e.size + 255) // 256,), (256,), (e.size // n, n, e, order, lut, out))
    return out


def detect(cube):
    """Return an H x W anomaly score map for a raw H x W x bands NumPy array.

    Larger scores indicate stronger anomalies. Use the default CuPy stream.
    """
    cube = np.asarray(cube)
    if cube.ndim != 3 or cube.dtype.kind not in "uif":
        raise ValueError("Expected a real numeric array with shape (height, width, bands)")
    h, w, d = cube.shape
    if cp.cuda.get_current_stream().ptr != 0:
        raise RuntimeError("Run detect on the default CUDA stream")
    if min(h, w) < 13:
        raise ValueError("USTM requires both spatial dimensions >=13")
    if d < 64:
        raise ValueError("At least 64 input channels required")
    if h * w < 768 + 49:
        raise ValueError("Fewer than 768 candidates outside the central 7 x 7 window")
    if d > 64:
        cube = cube[:, :, select_bands(cube)]
    cube = cube.astype(np.float64, copy=False)

    # Standardized spectra and their PCA-whitened representation.
    raw = cube.reshape(h * w, 64)
    flat = np.ascontiguousarray((raw - raw.mean(0)) / np.maximum(raw.std(0), 1e-12))
    white = whiten(flat)
    rank_lut = np.arange(2 * h * w, dtype=np.float64) / (2 * h * w)
    lut = cp.asarray(-np.log1p(-rank_lut))
    ranks = cp.asarray(rank_lut)
    p = trend(h, w, flat, white, lut)
    retrieval = raw[:, ::2] / np.maximum(np.linalg.norm(raw[:, ::2], axis=1, keepdims=True), 1e-12)
    emb = cp.asarray(np.ascontiguousarray(whiten(retrieval)))

    # HASC. Near/far background fit, held-out calibration, and equal spatial mixing.
    def rank(v):
        return rank_value(v, ranks)

    t = 0.5 * (p + rank_value(ring_score(raw, h, w, rank(p) <= 0.95), lut))

    # Spectral branch: three fits with two candidate pool updates.
    rx = rank((cp.asarray(white) ** 2).sum(axis=1))
    off = search_offsets(h, w)
    a = cp.asarray(np.ascontiguousarray(flat[:, :32]))
    pool = cp.ones(h * w, dtype=bool)
    for j in range(3):
        refs = retrieve(h, w, off, pool, emb)
        s = rank_value(robust(a, refs), lut)
        del refs
        if j == 0:
            pool = rank(cp.maximum(rx, rank(s))) <= 0.95
        if j == 1:
            pool = rank(s) <= 0.95
    del emb, a, off

    # EPJD: connect spatial neighbors and both sets of spectral neighbors.
    x = cp.asarray(flat.reshape(h, w, 64))
    coord, first = lag_embedding(x)
    fields = {}
    fields["lag_ids"], fields["lag_w"] = nonlocal_edges(coord)
    del coord
    fields["raw_ids"], fields["raw_w"] = nonlocal_edges(first)
    fields["grid_ids"], fields["grid_w"] = spatial_grid(h, w)
    g, r, l, degree = build(fields, cube.shape)
    g["wn0"] = mix_edges(g, r, l, degree)
    return joint_decision(h, w, s, t, g).get()


def mix_edges(g, r, l, degree):
    r = r / r.mean()
    l = l / l.mean()
    i, j = g["ei"], g["ej"]
    local = g["local_degree"]
    degree_r = degree(r)
    expected = local * (degree_r.sum() / local.sum())
    x = degree_r / cp.maximum(expected, 1.0e-10)
    p = 1 / (1 + x[i] * x[j])
    return (1 - p) * r + p * l


def search_offsets_full(h, w):
    y, x = np.mgrid[1 - h : h, 1 - w : w]
    ok = np.maximum(abs(y), abs(x)) > 3
    xy = np.stack((y[ok], x[ok]), axis=1).astype(np.int32)
    return cp.asarray(xy[np.argsort((xy * xy).sum(1), kind="stable")])


if __name__ == "__main__":
    import argparse
    from scipy.io import loadmat

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Raw .mat cube (data key) or .npy cube")
    parser.add_argument("output", help="Destination .npy score map")
    args = parser.parse_args()
    if args.input.lower().endswith(".mat"):
        mat = loadmat(args.input, variable_names=["data"])
        if "data" not in mat:
            parser.error("The MAT file must contain the hyperspectral cube under 'data'")
        cube = mat["data"]
    else:
        cube = np.load(args.input, allow_pickle=False)
    np.save(args.output, detect(cube))
