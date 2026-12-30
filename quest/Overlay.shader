Shader "ModestLens/Overlay" {
  Properties { _MainTex ("Garment", 2D) = "black" {} _Alpha ("Alpha", 2D) = "black" {} }
  SubShader { Tags { "Queue"="Transparent" "RenderType"="Transparent" } Blend SrcAlpha OneMinusSrcAlpha, One OneMinusSrcAlpha ZWrite Off Cull Off
    Pass { CGPROGRAM
      #pragma vertex vert
      #pragma fragment frag
      #pragma multi_compile_instancing
      #include "UnityCG.cginc"
      sampler2D _MainTex, _Alpha;
      struct a { float4 v : POSITION; float2 uv : TEXCOORD0; UNITY_VERTEX_INPUT_INSTANCE_ID };
      struct f { float4 p : SV_POSITION; float2 uv : TEXCOORD0; UNITY_VERTEX_OUTPUT_STEREO };
      f vert(a i) { f o; UNITY_SETUP_INSTANCE_ID(i); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o); o.p = UnityObjectToClipPos(i.v); o.uv = i.uv; return o; }
      fixed4 frag(f i) : SV_Target { return fixed4(tex2D(_MainTex, i.uv).rgb, tex2D(_Alpha, i.uv).r); }
      ENDCG } } }
