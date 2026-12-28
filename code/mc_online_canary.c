// Monte Carlo: online canary allocation under a daily budget K
// Methods: Random, FixedThreshold(yesterday), Chunked 1/e, Kleinberg(2005),
//          PathB v1 (original code), PathB v2 (quantile + budget pacing + regime reset), Oracle top-K
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned long long s[2];
static inline unsigned long long rotl(unsigned long long x,int k){return (x<<k)|(x>>(64-k));}
static inline unsigned long long nxt(void){unsigned long long s0=s[0],s1=s[1],r=s0+s1;s1^=s0;s[0]=rotl(s0,55)^s1^(s1<<14);s[1]=rotl(s1,36);return r;}
static inline double unif(void){return (nxt()>>11)*(1.0/9007199254740992.0);}
static inline double gauss(void){double u=unif(),v=unif();if(u<1e-300)u=1e-300;return sqrt(-2*log(u))*cos(2*M_PI*v);}

// regimes: prose, code, financial
static const double MU0[3]={0.0,1.5,-1.0}, SD0[3]={1.0,0.7,1.2};
static double MU[3],SD[3],GOFF=0,GSC=1; static double DRIFT=0;
static void newday(void){GOFF=DRIFT*gauss();GSC=exp(0.5*DRIFT*gauss());for(int i=0;i<3;i++){MU[i]=MU0[i]+DRIFT*gauss();SD[i]=SD0[i]*exp(0.3*DRIFT*gauss());}}

static void gen(double*z,int N,double pstay,int stationary){
  int r=(int)(unif()*3);
  for(int t=0;t<N;t++){
    if(stationary){z[t]=GOFF+GSC*gauss();continue;}
    if(t>0 && unif()>pstay){int d=1+(int)(unif()*2);r=(r+d)%3;}
    z[t]=MU[r]+SD[r]*gauss();
  }
}
static int cmpd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return (x<y)-(x>y);} // descending

static double oracle(const double*z,int N,int K,double*tmp){memcpy(tmp,z,N*sizeof(double));qsort(tmp,N,sizeof(double),cmpd);double s_=0;for(int i=0;i<K;i++)s_+=tmp[i];return s_;}

static double m_random(const double*z,int N,int K,int*used,int*idx){
  for(int i=0;i<N;i++)idx[i]=i;
  double s_=0;for(int i=0;i<K;i++){int j=i+(int)(unif()*(N-i));int t=idx[i];idx[i]=idx[j];idx[j]=t;s_+=z[idx[i]];}
  *used=K;return s_;
}
static double m_fixed(const double*z,int N,int K,double thr,int*used){
  double s_=0;int c=0;for(int t=0;t<N&&c<K;t++)if(z[t]>=thr){s_+=z[t];c++;}*used=c;return s_;
}
// chunked 1/e in arrival order (stream version of original Path A code)
static double m_fixed_fill(const double*z,int N,int K,double thr,int*used){
  double s_=0;int c=0;for(int t=0;t<N&&c<K;t++){if(z[t]>=thr||N-t<=K-c){s_+=z[t];c++;}}*used=c;return s_;
}
static double m_chunk(const double*z,int N,int K,int*used){
  int cs=N/K;double s_=0;
  for(int c=0;c<K;c++){int a=c*cs,b=a+cs;int k=(int)(cs/M_E);if(k<1)k=1;double bench=-1e300;
    for(int i=a;i<a+k;i++)if(z[i]>bench)bench=z[i];
    int ch=b-1;for(int i=a+k;i<b;i++)if(z[i]>=bench){ch=i;break;}
    s_+=z[ch];}
  *used=K;return s_;
}
// Kleinberg (2005) recursive multiple-choice secretary on z[a..b)
static char CH[2001];
static double kl_rec(const double*z,int a,int b,int K,int*cnt,double*tmp){
  int n=b-a; if(n<=0||K<=0)return 0;
  if(K==1){int k=(int)(n/M_E);double bench=-1e300;for(int i=a;i<a+k;i++)if(z[i]>bench)bench=z[i];
    for(int i=a+k;i<b;i++)if(z[i]>bench){(*cnt)++;CH[i]=1;return z[i];}return 0;}
  int m=0;for(int i=0;i<n;i++)if(unif()<0.5)m++;
  int l=K/2;double s_=0;int c1=0;
  s_+=kl_rec(z,a,a+m,l,&c1,tmp);
  double thr=-1e300;
  if(m>=l&&l>0){memcpy(tmp,z+a,m*sizeof(double));qsort(tmp,m,sizeof(double),cmpd);thr=tmp[l-1];}
  int c=c1;for(int i=a+m;i<b&&c<K;i++)if(z[i]>thr){s_+=z[i];c++;CH[i]=1;}
  *cnt+=c;return s_;
}
static double m_klein(const double*z,int N,int K,int*used,double*tmp){int c=0;double v=kl_rec(z,0,N,K,&c,tmp);*used=c;return v;}

// Path B v1: original code logic (chunks in arrival order, alpha*mean(last3), 3sigma reset)
static double m_pb1(const double*z,int N,int K,int*used){
  int cs=N/K;double s_=0;double a0=1.15,g=0.02;double w[4096];
  for(int c=0;c<K;c++){int st=c*cs,en=st+cs;int wn=0;double al=a0;int ch=en-1;
    for(int step=0,i=st;i<en;i++,step++){
      if(wn<3){w[wn++]=z[i];continue;}
      int lo=wn>5?wn-5:0;double mu=0,sd=0;int n=wn-lo;for(int j=lo;j<wn;j++)mu+=w[j];mu/=n;for(int j=lo;j<wn;j++)sd+=(w[j]-mu)*(w[j]-mu);sd=sqrt(sd/n)+1e-6;
      if(fabs(z[i]-mu)>3*sd){wn=0;w[wn++]=z[i];al=a0;}else{al=a0*exp(-g*step);w[wn++]=z[i];}
      int l3=wn>3?wn-3:0;double m3=0;for(int j=l3;j<wn;j++)m3+=w[j];m3/=(wn-l3);
      if(z[i]>=al*m3){ch=i;break;}
    }
    s_+=z[ch];}
  *used=K;return s_;
}
// Path B v2: rank-in-window threshold with budget pacing + mean-shift regime reset
#define W 300
#define SH 10
static double m_pb2(const double*z,int N,int K,int*used,int use_reset){
  static double buf[W];int head=0,wn=0;double s_=0;int c=0;
  for(int t=0;t<N&&c<K;t++){
    int remB=K-c,remN=N-t;double x=z[t];
    int accept=0;
    if(remN<=remB)accept=1;
    else if(wn>=SH){
      double q=1.0-(double)remB/remN; int less=0;
      for(int j=0;j<wn;j++)if(buf[j]<x)less++;
      if((double)less/wn>=q)accept=1;
    }
    if(accept){s_+=x;c++;}
    // update window
    if(wn<W){buf[wn++]=x;}else{buf[head]=x;head=(head+1)%W;}
    if(use_reset && wn>=2*SH){
      // mean of last SH vs rest
      double mA=0,mB=0,v=0;int nA=0,nB=0;
      // chronological order index: oldest at head if full
      for(int j=0;j<wn;j++){int idx=(wn<W)?j:(head+j)%W;double y=buf[idx];if(j>=wn-SH){mA+=y;nA++;}else{mB+=y;nB++;}}
      mA/=nA;mB/=nB;for(int j=0;j<wn;j++){int idx=(wn<W)?j:(head+j)%W;if(j<wn-SH)v+=(buf[idx]-mB)*(buf[idx]-mB);}
      double sd=sqrt(v/nB)+1e-6;
      if(fabs(mA-mB)>3*sd/sqrt((double)SH)){ // regime shift: keep only last SH
        double keep[SH];int k=0;for(int j=wn-SH;j<wn;j++){int idx=(wn<W)?j:(head+j)%W;keep[k++]=buf[idx];}
        for(int j=0;j<SH;j++)buf[j]=keep[j];wn=SH;head=0;
      }
    }
  }
  *used=c;return s_;
}

// ---- DLR (1972) optimal threshold policy for iid N(0,1), budget used exactly ----
#define NMAX 2001
#define KMAX 101
static double V[NMAX][KMAX];
static double Epos(double c){ // E[(X-c)+], X~N(0,1)
  double phi=exp(-0.5*c*c)/sqrt(2*M_PI), Q=0.5*erfc(c/sqrt(2)); return phi - c*Q;}
static void dlr_table(void){
  for(int n=0;n<NMAX;n++){ V[n][0]=0;
    for(int k=1;k<KMAX;k++){
      if(k>n){V[n][k]=-1e300;continue;}
      if(k==n){V[n][k]=0;continue;} // must accept all; mean 0
      double a=V[n-1][k-1], b=V[n-1][k]; double c=b-a; V[n][k]=b+Epos(c);
    }}
}
static double m_dlr(const double*z,int N,int K,double mu,double sd,int*used){
  double s_=0;int c=0;
  for(int t=0;t<N&&c<K;t++){int R=N-t,B=K-c;int acc;
    if(R<=B)acc=1; else {double thr=V[R-1][B]-V[R-1][B-1]; acc = z[t] >= mu+sd*thr;}
    if(acc){s_+=z[t];c++;}}
  *used=c;return s_;
}
static double Ve[2001][101]; static double YS[2001], YP[2002];
static int cmpa(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return (x>y)-(x<y);}
static double Epos_emp(double c,int M){ // E[(Y-c)+] for empirical Y (YS ascending, YP[i]=sum_{j>=i} YS[j])
  int lo=0,hi=M; while(lo<hi){int mid=(lo+hi)/2; if(YS[mid]>c)hi=mid; else lo=mid+1;}
  return (YP[lo]-(M-lo)*c)/M; }
static double m_dlr_emp(const double*z,int N,int K,const double*y,int*used){
  int M=N; memcpy(YS,y,M*sizeof(double)); qsort(YS,M,sizeof(double),cmpa);
  YP[M]=0; for(int i=M-1;i>=0;i--)YP[i]=YP[i+1]+YS[i]; double mu=YP[0]/M;
  for(int n=0;n<N;n++){ Ve[n][0]=0;
    for(int k=1;k<=K;k++){ if(k>n){Ve[n][k]=-1e300;continue;} if(k==n){Ve[n][k]=n*mu;continue;}
      double a=Ve[n-1][k-1], b=Ve[n-1][k]; Ve[n][k]=b+Epos_emp(b-a,M);} }
  double s_=0;int c=0;
  for(int t=0;t<N&&c<K;t++){int R=N-t,B=K-c;int acc; if(R<=B)acc=1; else acc = z[t] >= Ve[R-1][B]-Ve[R-1][B-1];
    if(acc){s_+=z[t];c++;}}
  *used=c;return s_;
}
int main(int argc,char**argv){ dlr_table();
  int T=argc>1?atoi(argv[1]):10000; DRIFT=argc>2?atof(argv[2]):0; s[0]=0x9E3779B97F4A7C15ULL;s[1]=0xD1B54A32D192ED03ULL;
  int Ns[2]={500,2000},Ks[3]={10,30,100};
  struct{const char*name;double p;int st;}R[3]={{"stationary",1,1},{"rare_shift(p=0.99)",0.99,0},{"frequent_shift(p=0.9)",0.9,0}};
  const char*mn[13]={"Random","FixedThr(yday)","Chunked1/e","Kleinberg05","PathB_v1","PathB_v2_noreset","PathB_v2","Oracle","DLR_true(stationary only)","DLR_yday_gauss","DLR_yday_empirical","Kleinberg05_fill","FixedThr_fill"};
  printf("regime,N,K,method,pct_oracle,se_pct,budget_used\n");
  double*z=malloc(2000*sizeof(double)),*y=malloc(2000*sizeof(double)),*tmp=malloc(2000*sizeof(double));int*idx=malloc(2000*sizeof(int));
  for(int r=0;r<3;r++)for(int a=0;a<2;a++)for(int b=0;b<3;b++){
    int N=Ns[a],K=Ks[b];double sum[13]={0},sq[13]={0},us[13]={0};
    for(int tr=0;tr<T;tr++){
      newday();gen(y,N,R[r].p,R[r].st); memcpy(tmp,y,N*sizeof(double));qsort(tmp,N,sizeof(double),cmpd);double thr=tmp[K-1];
      newday();gen(z,N,R[r].p,R[r].st);
      double o=oracle(z,N,K,tmp);int u;double v[13];int uu[13];
      v[0]=m_random(z,N,K,&u,idx);uu[0]=u;
      v[1]=m_fixed(z,N,K,thr,&u);uu[1]=u; v[12]=m_fixed_fill(z,N,K,thr,&u);uu[12]=u;
      v[2]=m_chunk(z,N,K,&u);uu[2]=u;
      memset(CH,0,sizeof(CH)); v[3]=m_klein(z,N,K,&u,tmp);uu[3]=u;
      { double f=v[3]; int c=u; for(int i=N-1;i>=0&&c<K;i--) if(!CH[i]){f+=z[i];c++;} v[11]=f; uu[11]=c; }
      v[4]=m_pb1(z,N,K,&u);uu[4]=u;
      v[5]=m_pb2(z,N,K,&u,0);uu[5]=u;
      v[6]=m_pb2(z,N,K,&u,1);uu[6]=u;
      v[7]=o;uu[7]=K;
      { double my=0,sy=0; for(int i=0;i<N;i++)my+=y[i]; my/=N; for(int i=0;i<N;i++)sy+=(y[i]-my)*(y[i]-my); sy=sqrt(sy/N);
        v[8]=R[r].st? m_dlr(z,N,K,GOFF,GSC,&u) : 0; uu[8]=R[r].st?u:0;
        v[9]=m_dlr(z,N,K,my,sy,&u); uu[9]=u; }
      v[10]=m_dlr_emp(z,N,K,y,&u); uu[10]=u;
      double mz=0;for(int i=0;i<N;i++)mz+=z[i];mz=mz/N*K;
      for(int m=0;m<13;m++){double rr=(v[m]-mz)/(o-mz);sum[m]+=rr;sq[m]+=rr*rr;us[m]+=(double)uu[m]/K;}
    }
    for(int m=0;m<13;m++){ if(m==8&&!R[r].st)continue; double mean=sum[m]/T,se=sqrt((sq[m]/T-mean*mean)/T);
      printf("%s,%d,%d,%s,%.2f,%.2f,%.1f\n",R[r].name,N,K,mn[m],100*mean,100*se,100*us[m]/T);}
    fflush(stdout);
  }
}
