#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Direct independent evaluation on the same integer lattice. Both native
// engines use distance tables and scoped parallel query partitions.
typedef struct { int x, rank; double count, sum; } Cell;
typedef struct {
    Cell *cells;
    int *starts;
    int n, offset, begin, end;
    int *x, *cat, *rank;
    double *y, *out, *gauss, ne, ord[64];
} Job;

static void *regress(void *arg) {
    Job *p = arg;
    for (int b=p->begin; b<p->end; b+=16) {
        double sw[16][4]={{0}}, sy[16][4]={{0}};
        int len=p->end-b<16?p->end-b:16;
        for (int lo=0; lo<p->n; lo+=256) {
            int end=lo+256<p->n?lo+256:p->n;
            for (int k=0;k<len;k++) {
                int i=b+k+p->offset;
                for (int j=lo; j<end; ++j) {
                    double a = p->cat[i]==p->cat[j] ? .75 : p->ne;
                    double w = a * p->ord[abs(p->rank[i]-p->rank[j])]
                                 * p->gauss[abs(p->x[i]-p->x[j])];
                    if (i==j) w=0;
                    sw[k][j%4]+=w;
                    sy[k][j%4]+=w*p->y[j];
                }
            }
        }
        for (int k=0;k<len;k++){
            double d=0,s=0;
            for(int j=0;j<4;j++){d+=sw[k][j]; s+=sy[k][j];}
            p->out[b+k]=s/d;
        }
    }
    return NULL;
}
// Apply the AA identity to pooled cells and to the matching category.
static void *grouped(void *arg) {
    Job *p=arg;
    for(int k=p->begin;k<p->end;k++) {
        int i=k+p->offset;
        double den=0,num=0;
        for(int subset=0;subset<2;subset++){
            int g=subset?p->cat[i]+1:0;
            double d[4]={0},s[4]={0};
            for(int j=p->starts[g];j<p->starts[g+1];j++){
                Cell a=p->cells[j];
                double w=p->gauss[abs(a.x-p->x[i])]*p->ord[abs(a.rank-p->rank[i])];
                d[j%4]+=w*a.count; s[j%4]+=w*a.sum;
            }
            double factor=subset?.75-p->ne:p->ne;
            for(int j=0;j<4;j++){den+=factor*d[j];num+=factor*s[j];}
        }
        if(!p->offset){den-=.75;num-=.75*p->y[i];}
        p->out[k]=num/den;
    }
    return NULL;
}

static void compress(Job *p,int low,int width,int ranks,int cats) {
    int size=width*ranks;
    Cell *bins=calloc((size_t)size*(cats+1),sizeof(Cell));
    p->starts=calloc(cats+2,sizeof(int));
    if(!bins||!p->starts) exit(1);
    for(int i=0;i<p->n;i++){
        int pos=p->rank[i]*width+p->x[i]-low;
        for(int k=0;k<2;k++){
            Cell *a=bins+pos+(k?p->cat[i]+1:0)*size;
            a->count+=1; a->sum+=p->y[i];
        }
    }
    int used=0;
    for(int g=0;g<=cats;g++){
        for(int i=0;i<size;i++){
            Cell a=bins[g*size+i];
            if(a.count) bins[used++]=(Cell){low+i%width,i/width,a.count,a.sum};
        }
        p->starts[g+1]=used;
    }
    p->cells=bins;
}
int main(int argc,char **argv) {
    if(argc!=5 && argc!=6) return 1;
    int n=atoi(argv[1]), m=atoi(argv[2]), len=n+m, count=m?m:n;
    double h=atof(argv[3]);
    if(n<1 || m<0 || len>1000000 || h<=0 || atoi(argv[4])<2) return 1;
    Job p={.n=n,.offset=m?n:0,.ne=.25/(atoi(argv[4])-1)};
    p.x=malloc(len*sizeof(int)); p.cat=malloc(len*sizeof(int));
    p.rank=malloc(len*sizeof(int)); p.y=malloc(len*sizeof(double));
    p.out=malloc(count*sizeof(double)); p.gauss=malloc(20001*sizeof(double));
    if (!p.x||!p.cat||!p.rank||!p.y||!p.out||!p.gauss) return 1;
    int low=10000,high=-10000,ranks=0,cats=atoi(argv[4]);
    if(cats>1024) return 1;
    for(int i=0;i<len;i++){
        if(scanf("%d%d%d%lf",&p.x[i],&p.cat[i],&p.rank[i],&p.y[i])!=4
          || p.rank[i]<0 || p.rank[i]>=64 || p.x[i]<-10000 || p.x[i]>10000) return 1;
        if(p.cat[i]<0 || p.cat[i]>=cats) return 1;
        if(p.rank[i]>=ranks) ranks=p.rank[i]+1;
        if(p.x[i]<low) low=p.x[i];
        if(p.x[i]>high) high=p.x[i];
    }
    int threads=sysconf(_SC_NPROCESSORS_ONLN);
    if(threads>(count+63)/64) threads=(count+63)/64;
    pthread_t ids[threads];
    Job jobs[threads];
    for(int run=0;run<8;run++){
        double start=seconds();
        for(int i=0;i<=high-low;i++) p.gauss[i]=exp(-.5*(i/h)*(i/h));
        for(int i=0;i<64;i++) p.ord[i]=i?ldexp(.5,-i):1;
        if(argc==6) compress(&p,low,high-low+1,ranks,cats);
        for(int i=0;i<threads;i++){
            jobs[i]=p;
            jobs[i].begin=count*i/threads; jobs[i].end=count*(i+1)/threads;
            if(pthread_create(&ids[i],NULL,argc==6?grouped:regress,&jobs[i])) return 1;
        }
        for(int i=0;i<threads;i++) if(pthread_join(ids[i],NULL)) return 1;
        free(p.cells);free(p.starts);
        double elapsed=seconds()-start;
        if(run) printf("%.17g\n",elapsed);
    }
    for(int i=0;i<count;i++) printf("%.17g\n",p.out[i]);
    free(p.x);free(p.cat);free(p.rank);free(p.y);free(p.out);free(p.gauss);
}
