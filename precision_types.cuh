struct DS {
 float h,l;
 __device__ DS():h(0),l(0){}
 __device__ DS(int a):h(float(a)),l(0){}
 __device__ DS(double a):h(float(a)),l(float(a-double(h))){}
 __device__ DS(float a,float b):h(a),l(b){}
 __device__ explicit operator double()const{return double(h)+double(l);}
};
__device__ DS operator+(DS a,DS b){
 float s=a.h+b.h,v=s-a.h,e=(a.h-(s-v))+(b.h-v)+a.l+b.l;
 float h=s+e;return DS(h,e-(h-s));
}
__device__ DS operator-(DS a,DS b){return a+DS(-b.h,-b.l);}
__device__ DS operator*(DS a,DS b){
 float p=a.h*b.h,e=fmaf(a.h,b.h,-p)+a.h*b.l+a.l*b.h+a.l*b.l;
 float h=p+e;return DS(h,e-(h-p));
}
__device__ DS& operator+=(DS&a,DS b){a=a+b;return a;}
__device__ DS& operator-=(DS&a,DS b){a=a-b;return a;}
struct DD{
 double h,l;
 __device__ DD():h(0),l(0){}
 __device__ DD(int a):h(a),l(0){}
 __device__ DD(double a):h(a),l(0){}
 __device__ DD(double a,double b):h(a),l(b){}
 __device__ explicit operator double()const{return h+l;}
};
__device__ DD operator+(DD a,DD b){
 double s=a.h+b.h,v=s-a.h,e=(a.h-(s-v))+(b.h-v)+a.l+b.l;
 double h=s+e;return DD(h,e-(h-s));
}
__device__ DD operator-(DD a,DD b){return a+DD(-b.h,-b.l);}
__device__ DD operator*(DD a,DD b){
 double p=a.h*b.h,e=fma(a.h,b.h,-p)+a.h*b.l+a.l*b.h+a.l*b.l;
 double h=p+e;return DD(h,e-(h-p));
}
__device__ DD& operator+=(DD&a,DD b){a=a+b;return a;}
__device__ DD& operator-=(DD&a,DD b){a=a-b;return a;}
