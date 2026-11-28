#pragma once
/*
Arithmetic adapted from the pinned Strata/GGML source under the MIT License:
Copyright (c) 2026 Niko1221 and the Strata contributors
Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Integer dot bodies adapted from own ops/mixed_q8_gpu.py _SOURCE.
// Unlike its fmad=false wrapper, the grouped consumer allows contraction.

__device__ __forceinline__ unsigned int signed_word(unsigned int v, unsigned int signs) {
    const unsigned int mask=__vcmpne4(((signs&3)<<7)|((signs&12)<<21),0);
    return __vsub4(v^mask,mask);
}
template<int F> __device__ __forceinline__ unsigned int grid_word(const unsigned char* shared,int offset) {
#ifdef SHARED_IQ_GRID
    if(shared) return *(const unsigned int*)(shared+offset);
#endif
    if constexpr(F==0) return u32(iq2s_grid+offset);
    if constexpr(F==1) return u32(iq3s_grid+offset);
    return u32(iq3xxs_grid+offset);
}
template<int F> __device__ __forceinline__ int codes4(const unsigned char* b,int g,int j,const unsigned char* grid=nullptr) {
    if constexpr(F==0) {
        int l=j/2;
        int idx=b[2+4*g+l]|(((b[66+g]>>(2*l))&3)<<8);
        return signed_word(grid_word<F>(grid,8*idx+4*(j%2)),b[34+4*g+l]>>(4*(j%2)));
    } else if constexpr(F==1 || F==2) {
        int idx=b[2+8*g+j];
        unsigned int signs;
        if constexpr(F==1) {
            idx|=((b[66+g]>>j)&1)<<8;
            signs=b[74+4*g+j/2]>>(4*(j%2));
            return signed_word(grid_word<F>(grid,4*idx),signs);
        } else {
            unsigned int aux=u32(b+66+4*g);
            signs=ksigns_iq2xs[(aux>>(7*(j/2)))&127]>>(4*(j%2));
            return signed_word(grid_word<F>(grid,4*idx),signs);
        }
    } else {
        unsigned int result=0;
        #pragma unroll
        for(int t=0;t<4;++t) {
            int col=4*j+t,code;
            if constexpr(F==5) code=((b[2+col/4]>>(2*(col%4)))&3)-1;
            else {
                int off=F==4 ? 8+16*g : 2;
                code=kvalues_iq4nl[(b[off+col%16]>>(4*(col/16)))&15];
            }
            result|=(unsigned int)(unsigned char)code<<(8*t);
        }
        return (int)result;
    }
}
template<int F> __device__ __forceinline__ float k_part(const unsigned char* w,const unsigned char* q,int p) {
    if constexpr(F==6 || F==7) {
        const unsigned char* b=w+(long long)(p/16)*(F==6?144:176);
        int group=2*((p%16)/4),chunk=p%4;
        const unsigned char* a=q+(long long)(p/16)*8*36;
        const unsigned char* qs=b+(F==6?16:48)+16*group+4*chunk;
        unsigned int v0=u32(qs),v1=u32(qs+16),h0=0,h1=0;
        if constexpr(F==7) { h0=u32(b+16+4*chunk)>>group; h1=u32(b+32+4*chunk)>>group; }
        float sd=0.f,sm=0.f;
        #pragma unroll
        for(int i=0;i<2;++i) {
            int g=group+i,sc,mi;
            const unsigned char* scales=b+4;
            if(g<4) { sc=scales[g]&63; mi=scales[g+4]&63; }
            else { sc=(scales[g+4]&15)|((scales[g-4]>>6)<<4); mi=(scales[g+4]>>4)|((scales[g]>>6)<<4); }
            int c0=(v0>>(4*i))&0x0f0f0f0f,c1=(v1>>(4*i))&0x0f0f0f0f;
            if constexpr(F==7) { c0|=((h0>>i)<<4)&0x10101010; c1|=((h1>>i)<<4)&0x10101010; }
            const unsigned char* ai=a+g*36;
            int u0=(int)u32(ai+4+4*chunk),u1=(int)u32(ai+20+4*chunk);
            int dot=__dp4a(c0,u0,__dp4a(c1,u1,0));
            int sum=__dp4a(0x01010101,u0,__dp4a(0x01010101,u1,0));
            float dx=__half2float(__ushort_as_half((unsigned short)u16(ai)));
            sd+=dx*(float)(dot*sc); sm+=dx*(float)(sum*mi);
        }
        float dw=__half2float(__ushort_as_half((unsigned short)u16(b)));
        float dm=__half2float(__ushort_as_half((unsigned short)u16(b+2)));
        return dw*sd-dm*sm;
    } else if constexpr(F==8) {
        const unsigned char* b=w+(long long)(p/32)*210;
        const unsigned char* a=q+(long long)(p/32)*8*36;
        int j=p%32,off=4*(j/16)+(j%16)/8,scale=8*(j/16)+(j%16)/4;
        unsigned int vl=u32(b+4*j),vh=u32(b+128+4*(8*(j/16)+j%8))>>(2*((j%16)/8));
        float sum=0.f;
        #pragma unroll
        for(int i=0;i<2;++i) {
            unsigned int lo=(vl>>(4*i))&0x0f0f0f0f,hi=((vh>>(4*i))<<4)&0x30303030;
            int codes=(int)__vsubss4(lo|hi,0x20202020);
            const unsigned char* ai=a+(off+2*i)*36;
            int dot=__dp4a(codes,(int)u32(ai+4+4*(j%8)),0);
            float dx=__half2float(__ushort_as_half((unsigned short)u16(ai)));
            sum+=dx*(float)(dot*(int)((const signed char*)b)[192+scale+4*i]);
        }
        return __half2float(__ushort_as_half((unsigned short)u16(b+208)))*sum;
    } else {
        const unsigned char* b=w+(long long)(p/4)*34;
        const unsigned char* a=q+(long long)(p/4)*36;
        int dot=0;
        #pragma unroll
        for(int i=0;i<2;++i) dot=__dp4a((int)u32(b+2+4*(2*(p%4)+i)),(int)u32(a+4+4*(2*(p%4)+i)),dot);
        float dw=__half2float(__ushort_as_half((unsigned short)u16(b)));
        float dx=__half2float(__ushort_as_half((unsigned short)u16(a)));
        return dw*dx*(float)dot;
    }
}
template<int F> __device__ __forceinline__ int n_parts(int k) {
    return k/((F==3 || F==6 || F==7)?16:F>=8?8:32);
}
template<int F> __device__ __forceinline__ float part(const unsigned char* w,const unsigned char* q,int p,const unsigned char* grid=nullptr) {
    if constexpr(F>=6) return k_part<F>(w,q,p);
    const int wb=F==3 ? p/2 : F==5 ? p/2 : p/8;
    const int bytes=F==0?82:F==1?110:F==2?98:F==3?18:F==4?136:18;
    const unsigned char* b=w+(long long)wb*bytes;
    const int g=(F==3 || F==5)?p%2:p%8;
    const unsigned char* a=q+(long long)(F==3?p/2:p)*36;
    int s0=0,s1=0;
    #pragma unroll
    for(int j=0;j<8;++j) {
        if constexpr(F==3) {
            // Two 16-value parts per IQ4_NL block, same call partition as Strata.
            if(j<4) {
                int chunk=(j/2)+2*g+4*(j%2);
                s0=__dp4a(codes4<F>(b,0,chunk),(int)u32(a+4+4*chunk),s0);
            }
        } else {
            int word;
            if constexpr(F==5) {
                unsigned int v=0;
                #pragma unroll
                for(int t=0;t<4;++t) {
                    int c=32*g+4*j+t;
                    int code=((b[2+c/4]>>(2*(c%4)))&3)-1;
                    v|=(unsigned int)(unsigned char)code<<(8*t);
                }
                word=(int)v;
            } else word=codes4<F>(b,g,j,grid);
            if constexpr(F==0) {
                if(j<4) s0=__dp4a(word,(int)u32(a+4+4*j),s0);
                else s1=__dp4a(word,(int)u32(a+4+4*j),s1);
            } else s0=__dp4a(word,(int)u32(a+4+4*j),s0);
        }
    }
    if constexpr(F==0) s0=(s0*(b[74+g]&15)+s1*(b[74+g]>>4)+(s0+s1)/2)/4;
    if constexpr(F==1) s0*=1+2*((b[106+g/2]>>(4*(g%2)))&15);
    if constexpr(F==2) s0=((int)(u32(b+66+4*g)>>28)*s0+s0/2)/2;
    if constexpr(F==4) s0*=(((b[4+g/2]>>(4*(g%2)))&15)|(((u16(b+2)>>(2*g))&3)<<4))-32;
    float wd=__half2float(__ushort_as_half((unsigned short)u16(b)));
    float xd=__half2float(__ushort_as_half((unsigned short)u16(a)));
    return (wd*xd)*(float)s0; // Permit original grouped lane FMA contraction.
}
