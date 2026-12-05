/* ==========================================================================
   script.js — Motor WebGL nativo híbrido (Malla botánica + Point-Lines GLSL)
   Consume `flores_data.json` de forma estática (compatible con VS Code
   Live Server y GitHub Pages) para renderizar lirios rosa y tulipanes rosa
   hiperdetallados sobre fondo negro puro (#000000).
   ========================================================================== */

(() => {
  "use strict";

  const canvas = document.getElementById("gl");
  const loaderEl = document.getElementById("loader");
  const envelopeStage = document.getElementById("envelope-stage");
  const envelopeBtn = document.getElementById("envelope-btn");
  const bouquetUI = document.getElementById("bouquet-ui");
  const interactionHint = document.getElementById("interaction-hint");
  const resetViewBtn = document.getElementById("reset-view-btn");
  const replayBtn = document.getElementById("replay-btn");
  const errorBanner = document.getElementById("error-banner");

  // ------------------------------------------------------------------------
  // Utilidades matemáticas de matrices 4x4 (Column-major para WebGL)
  // ------------------------------------------------------------------------
  function mat4Perspective(fovyRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovyRad * 0.5);
    const nf = 1.0 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      const b0 = b[col * 4];
      const b1 = b[col * 4 + 1];
      const b2 = b[col * 4 + 2];
      const b3 = b[col * 4 + 3];
      out[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
      out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
      out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return out;
  }

  function mat4Translate(tx, ty, tz) {
    return new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      tx, ty, tz, 1,
    ]);
  }

  function mat4RotateX(rad) {
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    return new Float32Array([
      1, 0, 0, 0,
      0, c, s, 0,
      0, -s, c, 0,
      0, 0, 0, 1,
    ]);
  }

  function mat4RotateY(rad) {
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    return new Float32Array([
      c, 0, -s, 0,
      0, 1, 0, 0,
      s, 0, c, 0,
      0, 0, 0, 1,
    ]);
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.hidden = false;
    loaderEl.classList.add("is-hidden");
  }

  // ------------------------------------------------------------------------
  // Inicialización del contexto WebGL
  // ------------------------------------------------------------------------
  const gl = canvas.getContext("webgl", {
    antialias: true,
    alpha: false,
    depth: true,
    powerPreference: "high-performance",
  }) || canvas.getContext("experimental-webgl");

  if (!gl) {
    showError("Tu navegador no soporta WebGL. Abre esta página en Chrome, Safari, Edge o Firefox actualizado.");
    return;
  }

  function compileShader(type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`Error compilando shader: ${log}`);
    }
    return shader;
  }

  function createProgram(vsSource, fsSource) {
    const vs = compileShader(gl.VERTEX_SHADER, vsSource);
    const fs = compileShader(gl.FRAGMENT_SHADER, fsSource);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      throw new Error(`Error enlazando programa WebGL: ${log}`);
    }
    return prog;
  }

  // ------------------------------------------------------------------------
  // Shaders GLSL compartidos: animación orgánica y emergencia del ramo
  // ------------------------------------------------------------------------
  const COMMON_ANIM_GLSL = `
    vec3 computeAnimatedPos(vec3 pos, float sway, float time, float reveal) {
      float heightNorm = clamp((pos.y + 1.45) / 2.95, 0.0, 1.0);
      float localRev = smoothstep(heightNorm * 0.34, 0.42 + heightNorm * 0.58, reveal);
      float invRev = 1.0 - localRev;

      vec3 origin = vec3(0.02, -0.78, 0.05);
      vec3 radial = pos - origin;
      float swirl = invRev * 1.50 * sway;
      float cs = cos(swirl);
      float sn = sin(swirl);
      vec3 swirled = vec3(
        radial.x * cs - radial.z * sn,
        radial.y * (0.35 + 0.65 * localRev) - invRev * 0.30,
        radial.x * sn + radial.z * cs
      );
      vec3 p = origin + swirled * (0.14 + 0.86 * localRev);

      float phase = pos.x * 2.10 + pos.z * 1.85 + pos.y * 0.75;
      float breezeX = sin(time * 1.02 + phase) * 0.020 + sin(time * 2.25 + phase * 1.7) * 0.005;
      float breezeZ = cos(time * 0.88 + phase * 1.15) * 0.015;
      float breathe = sin(time * 1.35 + pos.y * 1.75) * 0.007;
      vec3 breathDir = normalize(vec3(pos.x, max(pos.y + 0.45, 0.12), pos.z + 0.35) + 0.0001);

      p += (vec3(breezeX, 0.0, breezeZ) + breathDir * breathe) * sway * localRev;
      return p;
    }

    float computeRevealAlpha(vec3 pos, float reveal) {
      float heightNorm = clamp((pos.y + 1.45) / 2.95, 0.0, 1.0);
      return smoothstep(heightNorm * 0.30, 0.38 + heightNorm * 0.52, reveal);
    }
  `;

  // 1. Malla botánica fotorrealista (Lirios + Tulipanes + Capullos + Tallos + Hojas)
  const MESH_VS = `
    attribute vec3 aPos;
    attribute vec3 aNorm;
    attribute vec2 aUV;
    attribute float aPartType;
    attribute float aVariant;
    attribute float aSway;

    uniform mat4 uProj;
    uniform mat4 uView;
    uniform mat4 uModel;
    uniform float uTime;
    uniform float uReveal;

    varying vec3 vNormal;
    varying vec3 vViewPos;
    varying vec2 vUV;
    varying float vPartType;
    varying float vVariant;
    varying float vAlpha;

    ${COMMON_ANIM_GLSL}

    void main() {
      vec3 animPos = computeAnimatedPos(aPos, aSway, uTime, uReveal);
      vec4 worldPos = uModel * vec4(animPos, 1.0);
      vec4 viewPos = uView * worldPos;
      gl_Position = uProj * viewPos;

      vNormal = (uModel * vec4(aNorm, 0.0)).xyz;
      vViewPos = viewPos.xyz;
      vUV = aUV;
      vPartType = aPartType;
      vVariant = aVariant;
      vAlpha = computeRevealAlpha(aPos, uReveal);
    }
  `;

  const MESH_FS = `
    precision mediump float;

    varying vec3 vNormal;
    varying vec3 vViewPos;
    varying vec2 vUV;
    varying float vPartType;
    varying float vVariant;
    varying float vAlpha;

    // Motas oscuras nítidas y orgánicas en los pétalos de lirio (estilo Stargazer)
    float lilySpots(float u, float v, float seed) {
      vec2 p = vec2(u * 14.5, v * 8.4 + seed * 11.3);
      vec2 ip = floor(p);
      vec2 fp = fract(p);
      float minD = 1.0;
      for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
          vec2 cell = ip + vec2(float(dx), float(dy));
          vec2 h = vec2(
            fract(sin(dot(cell, vec2(127.1, 311.7))) * 43758.5453),
            fract(sin(dot(cell, vec2(269.5, 183.3))) * 43758.5453)
          );
          vec2 offset = vec2(float(dx), float(dy)) + 0.18 + 0.64 * h - fp;
          offset.x *= 1.32;
          offset.y *= 0.88;
          float radius = 0.14 + 0.11 * fract(h.x * 13.7 + h.y * 7.3);
          float d = length(offset) / radius;
          minD = min(minD, d);
        }
      }
      return smoothstep(1.0, 0.52, minD);
    }

    void main() {
      if (vAlpha < 0.04) discard;

      vec3 N = normalize(vNormal);
      if (!gl_FrontFacing) N = -N;
      vec3 V = normalize(-vViewPos);

      float u = vUV.x;
      float v = vUV.y;

      vec3 albedo = vec3(0.9, 0.3, 0.55);
      float gloss = 0.22;
      float translucency = 0.45;
      float rimBoost = 0.28;

      if (vPartType < 0.5) {
        // 0: Tépalo de Lirio Rosa (borde blanco ondulado, garganta verde-oro, motas oscuras)
        float feather = 0.068 * sin(u * 29.0 + vVariant * 14.0)
                      + 0.032 * cos(u * 57.0 - vVariant * 9.0)
                      + 0.016 * sin(u * 94.0);
        float edgeDist = abs(v) + feather;
        float whiteRim = smoothstep(0.64, 0.86, edgeDist);
        float tipRim = smoothstep(0.84, 0.96, u);
        float rimMask = max(whiteRim, tipRim);

        // Venas longitudinales sedosas
        float vein = 0.5 + 0.5 * sin(v * 52.0 + sin(u * 7.5) * 1.4);
        vec3 deepCrimson = vec3(0.75, 0.045, 0.30);
        vec3 vividPink   = vec3(0.93, 0.24, 0.54);
        vec3 blushTrans  = vec3(0.98, 0.66, 0.79);
        vec3 pureWhite   = vec3(0.99, 0.96, 0.98);

        vec3 body = mix(deepCrimson, vividPink, smoothstep(0.08, 0.58, abs(v)));
        body *= (0.93 + 0.13 * vein);
        // Nervadura central luminosa
        body = mix(body, vec3(0.96, 0.52, 0.72), smoothstep(0.14, 0.0, abs(v)) * smoothstep(0.18, 0.65, u) * 0.48);

        // Garganta verde-lima / oro hacia la base
        float nectarMask = smoothstep(0.28, 0.02, u) * smoothstep(0.38, 0.0, abs(v));
        vec3 nectarCol = mix(vec3(0.55, 0.70, 0.16), vec3(0.93, 0.94, 0.55), smoothstep(0.04, 0.22, u));
        body = mix(body, nectarCol, nectarMask * 0.92);

        // Transición emplumada al borde blanco
        vec3 edgeMid = mix(body, blushTrans, smoothstep(0.52, 0.70, edgeDist));
        albedo = mix(edgeMid, pureWhite, rimMask);

        // Motas oscuras burdeos en cara interior (como en la foto)
        float spotZone = smoothstep(0.10, 0.22, u) * smoothstep(0.82, 0.64, u) * smoothstep(0.76, 0.50, abs(v));
        float spots = lilySpots(u, v, vVariant) * spotZone;
        if (!gl_FrontFacing) {
          // Cara trasera recurvada: rosa suave aterciopelado con motas apenas traslucidas
          albedo = mix(albedo, vec3(0.94, 0.60, 0.75), 0.30);
          spots *= 0.14;
        }
        albedo = mix(albedo, vec3(0.20, 0.012, 0.065), spots * 0.92);
        gloss = 0.28;
        translucency = 0.58;
        rimBoost = 0.34;

      } else if (vPartType < 1.5) {
        // 1: Filamentos de estambres y estilo del pistilo (verde lima -> amarillo pálido)
        albedo = mix(vec3(0.52, 0.70, 0.20), vec3(0.88, 0.90, 0.40), smoothstep(0.0, 0.85, u));
        gloss = 0.32;
        translucency = 0.35;

      } else if (vPartType < 2.5) {
        // 2: Anteras del lirio (terciopelo naranja-óxido con textura granular de polen)
        float pollen = 0.5 + 0.5 * sin(u * 85.0) * cos(v * 62.0);
        albedo = mix(vec3(0.72, 0.23, 0.03), vec3(0.96, 0.52, 0.09), 0.35 + 0.65 * pollen);
        gloss = 0.10;
        translucency = 0.22;
        rimBoost = 0.38;

      } else if (vPartType < 3.5) {
        // 3: Estigma trilobulado del pistilo
        albedo = mix(vec3(0.64, 0.20, 0.24), vec3(0.84, 0.42, 0.35), 0.4 + 0.6 * u);
        gloss = 0.35;

      } else if (vPartType < 4.5) {
        // 4: Tépalo de Tulipán Rosa (copa sedosa cerrada y semiabierta como en la foto)
        float pal = floor(vVariant + 0.05);
        bool isInner = fract(vVariant) > 0.25;

        vec3 cBase = vec3(0.95, 0.80, 0.84);
        vec3 cBody = vec3(0.84, 0.27, 0.49);
        vec3 cRim  = vec3(0.97, 0.68, 0.79);

        if (pal > 0.5 && pal < 1.5) {
          // Pastel sakura suave (como tulipán abajo-derecha)
          cBase = vec3(0.97, 0.86, 0.89);
          cBody = vec3(0.90, 0.48, 0.64);
          cRim  = vec3(0.99, 0.82, 0.88);
        } else if (pal >= 1.5 && pal < 2.5) {
          // Rosa peonía profundo
          cBase = vec3(0.92, 0.69, 0.77);
          cBody = vec3(0.75, 0.14, 0.39);
          cRim  = vec3(0.95, 0.54, 0.70);
        } else if (pal >= 2.5) {
          // Rosa flamenco cálido
          cBase = vec3(0.96, 0.82, 0.84);
          cBody = vec3(0.86, 0.33, 0.52);
          cRim  = vec3(0.98, 0.74, 0.82);
        }

        // Vetas sedosas verticales características del tulipán
        float stria = sin(v * 50.0 + sin(u * 5.5) * 0.9) * 0.55 + sin(v * 105.0) * 0.25;
        vec3 petal = mix(cBase, cBody, smoothstep(0.04, 0.36, u));
        float rimZone = max(smoothstep(0.76, 0.98, u), smoothstep(0.80, 0.98, abs(v)) * smoothstep(0.18, 0.68, u));
        petal = mix(petal, cRim, rimZone * 0.82);

        // Toque verde-crema en la unión con el tallo
        petal = mix(petal, vec3(0.85, 0.88, 0.70), smoothstep(0.08, 0.0, u) * 0.48);
        petal *= (0.95 + 0.075 * stria);

        // Sombra suave en pliegues de pétalos interiores para separar bien cada capa
        if (isInner) {
          petal *= (0.85 + 0.15 * smoothstep(0.45, 0.98, u));
        }

        albedo = clamp(petal, 0.0, 1.0);
        gloss = 0.24;
        translucency = 0.52;
        rimBoost = 0.32;

      } else if (vPartType < 5.5) {
        // 5: Centro interior de tulipanes semiabiertos
        albedo = mix(vec3(0.78, 0.68, 0.38), vec3(0.42, 0.10, 0.24), smoothstep(0.35, 0.85, u));
        gloss = 0.18;

      } else if (vPartType < 6.5) {
        // 6: Tallos botánicos verde oliva-esmeralda
        float grain = 0.5 + 0.5 * sin(v * 18.0);
        albedo = mix(vec3(0.24, 0.42, 0.11), vec3(0.44, 0.64, 0.20), 0.3 + 0.5 * u + 0.2 * grain);
        gloss = 0.20;
        translucency = 0.20;

      } else if (vPartType < 7.5) {
        // 7: Hojas de tulipán y lirio con nervadura central
        float midrib = smoothstep(0.16, 0.0, abs(v));
        float leafVein = 0.5 + 0.5 * sin(v * 32.0);
        vec3 darkLeaf = vec3(0.20, 0.38, 0.10);
        vec3 litLeaf  = vec3(0.45, 0.64, 0.22);
        albedo = mix(darkLeaf, litLeaf, smoothstep(0.08, 0.88, u) * (0.7 + 0.3 * leafVein));
        albedo = mix(albedo, vec3(0.58, 0.74, 0.32), midrib * 0.42);
        gloss = 0.22;
        translucency = 0.34;

      } else {
        // 8: Capullo de lirio verde-lima con rubor rosa
        albedo = mix(vec3(0.34, 0.56, 0.18), vec3(0.90, 0.42, 0.60), smoothstep(0.50, 0.96, u));
        gloss = 0.24;
        translucency = 0.35;
      }

      // Iluminación de estudio sobre fondo negro puro + translucidez floral
      vec3 L1 = normalize(vec3(-0.36, 0.62, 0.76));
      vec3 L2 = normalize(vec3(0.55, -0.18, 0.52));
      vec3 L3 = normalize(vec3(0.05, 0.72, -0.68)); // Contraluz suave para separar siluetas

      float diff1 = max(dot(N, L1), 0.0);
      float diff2 = max(dot(N, L2), 0.0);
      float backLight = max(-dot(N, L1), 0.0) * translucency + max(dot(N, L3), 0.0) * 0.24;
      float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.35);

      vec3 ambient = albedo * 0.34;
      vec3 diffuse = albedo * (0.64 * diff1 + 0.22 * diff2 + backLight);

      vec3 H = normalize(L1 + V);
      float spec = pow(max(dot(N, H), 0.0), 26.0) * gloss;
      vec3 specular = vec3(1.0, 0.92, 0.96) * spec;

      // Borde sedoso luminoso que separa claramente cada flor del fondo negro
      vec3 rimGlow = mix(albedo, vec3(1.0, 0.82, 0.91), 0.38) * fresnel * rimBoost;

      vec3 finalCol = clamp(ambient + diffuse + specular + rimGlow, 0.0, 1.0);
      gl_FragColor = vec4(finalCol, vAlpha);
    }
  `;

  // 2. Puntos luminosos sutiles sobre la superficie (PTS)
  const POINTS_VS = `
    attribute vec3 aPos;
    attribute vec3 aCol;
    attribute vec3 aNorm;
    attribute float aSize;
    attribute float aSway;

    uniform mat4 uProj;
    uniform mat4 uView;
    uniform mat4 uModel;
    uniform float uTime;
    uniform float uReveal;
    uniform float uPointScale;

    varying vec3 vColor;
    varying float vAlpha;

    ${COMMON_ANIM_GLSL}

    void main() {
      vec3 animPos = computeAnimatedPos(aPos, aSway, uTime, uReveal);
      vec4 viewPos = uView * (uModel * vec4(animPos, 1.0));
      gl_Position = uProj * viewPos;

      vec3 baseCol = aCol / 255.0;
      float twinkle = 0.65 + 0.35 * sin(uTime * 1.8 + aPos.x * 11.0 + aPos.y * 9.0);
      vColor = mix(baseCol, vec3(1.0, 0.92, 0.96), 0.22);
      vAlpha = computeRevealAlpha(aPos, uReveal) * 0.40 * twinkle;

      float dist = max(-viewPos.z, 0.75);
      gl_PointSize = clamp((aSize * uPointScale * 0.78) / dist, 1.1, 8.0);
    }
  `;

  const POINTS_FS = `
    precision mediump float;
    varying vec3 vColor;
    varying float vAlpha;

    void main() {
      if (vAlpha < 0.01) discard;
      vec2 d = gl_PointCoord - vec2(0.5);
      float r2 = dot(d, d);
      if (r2 > 0.25) discard;
      float soft = exp(-r2 * 13.0);
      gl_FragColor = vec4(vColor, soft * vAlpha);
    }
  `;

  // 3. Filamentos aterciopelados en bordes y anteras (HAIR)
  const HAIRS_VS = `
    attribute vec3 aPos;
    attribute vec3 aCol;
    attribute float aAlpha;
    attribute float aSway;
    attribute float aTip;

    uniform mat4 uProj;
    uniform mat4 uView;
    uniform mat4 uModel;
    uniform float uTime;
    uniform float uReveal;

    varying vec3 vColor;
    varying float vAlpha;

    ${COMMON_ANIM_GLSL}

    void main() {
      vec3 animPos = computeAnimatedPos(aPos, aSway, uTime, uReveal);
      float tipPhase = aPos.x * 7.5 + aPos.y * 5.2 + aPos.z * 6.1;
      animPos += vec3(
        sin(uTime * 2.6 + tipPhase),
        cos(uTime * 2.1 + tipPhase * 1.3),
        sin(uTime * 2.4 + tipPhase * 0.8)
      ) * (0.004 * aTip * smoothstep(0.35, 1.0, uReveal));

      vec4 viewPos = uView * (uModel * vec4(animPos, 1.0));
      gl_Position = uProj * viewPos;

      vColor = aCol / 255.0;
      vAlpha = aAlpha * 0.65 * smoothstep(0.28, 0.96, uReveal);
    }
  `;

  const LINES_FS = `
    precision mediump float;
    varying vec3 vColor;
    varying float vAlpha;

    void main() {
      if (vAlpha < 0.005) discard;
      gl_FragColor = vec4(vColor, vAlpha);
    }
  `;

  // 4. Líneas delicadas de conexión orgánica (CONN)
  const CONN_VS = `
    attribute vec3 aPos;
    attribute vec3 aCol;
    attribute float aAlpha;
    attribute float aSway;

    uniform mat4 uProj;
    uniform mat4 uView;
    uniform mat4 uModel;
    uniform float uTime;
    uniform float uReveal;

    varying vec3 vColor;
    varying float vAlpha;

    ${COMMON_ANIM_GLSL}

    void main() {
      vec3 animPos = computeAnimatedPos(aPos, aSway, uTime, uReveal);
      vec4 viewPos = uView * (uModel * vec4(animPos, 1.0));
      gl_Position = uProj * viewPos;

      float shimmer = 0.70 + 0.30 * sin(uTime * 1.4 + aPos.y * 4.2 + aPos.x * 2.5);
      vColor = aCol / 255.0;
      vAlpha = aAlpha * shimmer * smoothstep(0.42, 1.0, uReveal);
    }
  `;

  // 5. Partículas flotantes de ambiente
  const AMBIENT_VS = `
    attribute vec3 aPos;
    attribute vec3 aCol;
    attribute float aPhase;

    uniform mat4 uProj;
    uniform mat4 uView;
    uniform float uTime;
    uniform float uReveal;
    uniform float uPointScale;

    varying vec3 vColor;
    varying float vAlpha;

    void main() {
      vec3 p = aPos;
      p.y += mod(uTime * 0.06 + aPhase, 3.2) - 1.6;
      p.x += sin(uTime * 0.52 + aPhase * 6.2831) * 0.14;
      p.z += cos(uTime * 0.45 + aPhase * 4.7123) * 0.12;

      vec4 viewPos = uView * vec4(p, 1.0);
      gl_Position = uProj * viewPos;

      float twinkle = 0.35 + 0.65 * (0.5 + 0.5 * sin(uTime * 1.85 + aPhase * 19.0));
      vColor = aCol;
      vAlpha = twinkle * mix(0.22, 0.72, smoothstep(0.0, 1.0, uReveal));

      float dist = max(-viewPos.z, 1.0);
      gl_PointSize = clamp((1.55 * uPointScale) / dist, 1.4, 8.5);
    }
  `;

  const AMBIENT_FS = `
    precision mediump float;
    varying vec3 vColor;
    varying float vAlpha;

    void main() {
      vec2 d = gl_PointCoord - vec2(0.5);
      float r2 = dot(d, d);
      if (r2 > 0.25) discard;
      float glow = exp(-r2 * 14.0);
      gl_FragColor = vec4(vColor, glow * vAlpha);
    }
  `;

  const progMesh = createProgram(MESH_VS, MESH_FS);
  const progPoints = createProgram(POINTS_VS, POINTS_FS);
  const progHairs = createProgram(HAIRS_VS, LINES_FS);
  const progConn = createProgram(CONN_VS, LINES_FS);
  const progAmbient = createProgram(AMBIENT_VS, AMBIENT_FS);

  function getLocations(prog, attribs, uniforms) {
    const a = {};
    for (const name of attribs) a[name] = gl.getAttribLocation(prog, name);
    const u = {};
    for (const name of uniforms) u[name] = gl.getUniformLocation(prog, name);
    return { a, u };
  }

  const locMesh = getLocations(
    progMesh,
    ["aPos", "aNorm", "aUV", "aPartType", "aVariant", "aSway"],
    ["uProj", "uView", "uModel", "uTime", "uReveal"]
  );
  const locPoints = getLocations(
    progPoints,
    ["aPos", "aCol", "aNorm", "aSize", "aSway"],
    ["uProj", "uView", "uModel", "uTime", "uReveal", "uPointScale"]
  );
  const locHairs = getLocations(
    progHairs,
    ["aPos", "aCol", "aAlpha", "aSway", "aTip"],
    ["uProj", "uView", "uModel", "uTime", "uReveal"]
  );
  const locConn = getLocations(
    progConn,
    ["aPos", "aCol", "aAlpha", "aSway"],
    ["uProj", "uView", "uModel", "uTime", "uReveal"]
  );
  const locAmbient = getLocations(
    progAmbient,
    ["aPos", "aCol", "aPhase"],
    ["uProj", "uView", "uTime", "uReveal", "uPointScale"]
  );

  // ------------------------------------------------------------------------
  // Partículas flotantes ambientales
  // ------------------------------------------------------------------------
  const AMBIENT_COUNT = 220;
  const ambientData = new Float32Array(AMBIENT_COUNT * 7);
  for (let i = 0; i < AMBIENT_COUNT; i++) {
    const angle = Math.random() * Math.PI * 2;
    const rad = 0.55 + Math.random() * 1.45;
    const idx = i * 7;
    ambientData[idx]     = Math.cos(angle) * rad;
    ambientData[idx + 1] = (Math.random() - 0.5) * 0.4;
    ambientData[idx + 2] = Math.sin(angle) * rad * 0.75 + 0.15;
    const warm = Math.random();
    ambientData[idx + 3] = 1.0;
    ambientData[idx + 4] = 0.58 + 0.34 * warm;
    ambientData[idx + 5] = 0.76 + 0.18 * (1.0 - warm);
    ambientData[idx + 6] = Math.random();
  }
  const ambientBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, ambientBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, ambientData, gl.STATIC_DRAW);

  // ------------------------------------------------------------------------
  // Carga estática de `flores_data.json`
  // ------------------------------------------------------------------------
  const uintExt = gl.getExtension("OES_element_index_uint");

  const bouquetState = {
    ready: false,
    meshVertBuffer: null,
    meshIdxBuffer: null,
    meshIdxCount: 0,
    meshIdxType: gl.UNSIGNED_SHORT,
    meshStrideBytes: 11 * 4,
    ptsBuffer: null,
    ptsCount: 0,
    ptsStrideBytes: 11 * 4,
    hairsBuffer: null,
    hairsCount: 0,
    hairsStrideBytes: 9 * 4,
    connBuffer: null,
    connCount: 0,
    connStrideBytes: 8 * 4,
    center: [0.04, 0.02, 0.22],
  };

  async function loadGeometry() {
    try {
      const response = await fetch("flores_data.json", { cache: "default" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();

      // Malla botánica indexada
      const meshVerts = new Float32Array(payload.mesh.vertices);
      const numVerts = meshVerts.length / payload.mesh.stride;
      const useUint32 = numVerts > 65535 && Boolean(uintExt);
      const meshIndices = useUint32
        ? new Uint32Array(payload.mesh.indices)
        : new Uint16Array(payload.mesh.indices);

      bouquetState.meshVertBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, bouquetState.meshVertBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, meshVerts, gl.STATIC_DRAW);
      bouquetState.meshStrideBytes = payload.mesh.stride * 4;

      bouquetState.meshIdxBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bouquetState.meshIdxBuffer);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, meshIndices, gl.STATIC_DRAW);
      bouquetState.meshIdxCount = meshIndices.length;
      bouquetState.meshIdxType = useUint32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;

      // Puntos, HAIR y CONN
      const ptsArray = new Float32Array(payload.points.data);
      bouquetState.ptsBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, bouquetState.ptsBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, ptsArray, gl.STATIC_DRAW);
      bouquetState.ptsCount = ptsArray.length / payload.points.stride;
      bouquetState.ptsStrideBytes = payload.points.stride * 4;

      const hairsArray = new Float32Array(payload.hairs.data);
      bouquetState.hairsBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, bouquetState.hairsBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, hairsArray, gl.STATIC_DRAW);
      bouquetState.hairsCount = hairsArray.length / payload.hairs.stride;
      bouquetState.hairsStrideBytes = payload.hairs.stride * 4;

      const connArray = new Float32Array(payload.connections.data);
      bouquetState.connBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, bouquetState.connBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, connArray, gl.STATIC_DRAW);
      bouquetState.connCount = connArray.length / payload.connections.stride;
      bouquetState.connStrideBytes = payload.connections.stride * 4;

      if (payload.meta && payload.meta.bounds && payload.meta.bounds.center) {
        bouquetState.center = payload.meta.bounds.center;
      }

      bouquetState.ready = true;
      loaderEl.classList.add("is-hidden");

      if (isOpened && !bloomStarted) {
        startBloom();
      }
    } catch (err) {
      console.error(err);
      const isFileProto = window.location.protocol === "file:";
      showError(
        isFileProto
          ? "Para cargar flores_data.json abre el proyecto con Open with Live Server en VS Code o súbelo a GitHub Pages."
          : "No se pudo cargar flores_data.json. Ejecuta `python generador_geometria.py` y asegúrate de subir `flores_data.json`."
      );
    }
  }

  // ------------------------------------------------------------------------
  // Cámara responsiva, interacción táctil y de ratón
  // ------------------------------------------------------------------------
  const viewState = {
    width: 1,
    height: 1,
    dpr: 1,
    aspect: 1,
    baseCamDist: 4.3,
    yaw: 0.0,
    pitch: 0.05,
    zoom: 1.0,
    targetYaw: 0.0,
    targetPitch: 0.05,
    targetZoom: 1.0,
    hoverX: 0.0,
    hoverY: 0.0,
    dragging: false,
    hasInteracted: false,
    pointers: new Map(),
    lastPinchDist: null,
  };

  function updateCanvasSize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);

    viewState.width = canvas.width;
    viewState.height = canvas.height;
    viewState.dpr = dpr;
    viewState.aspect = w / h;

    const tanHalfFov = Math.tan((42 * Math.PI) / 360);
    const halfH = 1.54;
    const halfW = 1.24;
    const distH = halfH / tanHalfFov;
    const distW = halfW / (tanHalfFov * viewState.aspect);
    viewState.baseCamDist = Math.max(distH, distW);
  }

  window.addEventListener("resize", updateCanvasSize, { passive: true });
  updateCanvasSize();

  function markInteracted() {
    if (!viewState.hasInteracted) {
      viewState.hasInteracted = true;
      interactionHint.classList.add("is-faded");
    }
  }

  canvas.addEventListener("pointerdown", (e) => {
    if (!isOpened) return;
    canvas.setPointerCapture(e.pointerId);
    viewState.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    viewState.dragging = true;
    markInteracted();
    if (viewState.pointers.size === 2) {
      const pts = Array.from(viewState.pointers.values());
      viewState.lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
    }
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!isOpened) return;
    viewState.hoverX = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1;
    viewState.hoverY = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1;

    if (!viewState.pointers.has(e.pointerId)) return;
    const prev = viewState.pointers.get(e.pointerId);
    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    viewState.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (viewState.pointers.size === 1) {
      viewState.targetYaw = clamp(viewState.targetYaw + dx * 0.0062, -1.15, 1.15);
      viewState.targetPitch = clamp(viewState.targetPitch + dy * 0.0052, -0.52, 0.58);
    } else if (viewState.pointers.size === 2) {
      const pts = Array.from(viewState.pointers.values());
      const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      if (viewState.lastPinchDist !== null && dist > 10) {
        const ratio = viewState.lastPinchDist / dist;
        viewState.targetZoom = clamp(viewState.targetZoom * ratio, 0.52, 1.65);
      }
      viewState.lastPinchDist = dist;
    }
  });

  function endPointer(e) {
    viewState.pointers.delete(e.pointerId);
    if (viewState.pointers.size < 2) viewState.lastPinchDist = null;
    if (viewState.pointers.size === 0) viewState.dragging = false;
  }

  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);

  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!isOpened) return;
      e.preventDefault();
      markInteracted();
      const factor = 1.0 + Math.sign(e.deltaY) * 0.08;
      viewState.targetZoom = clamp(viewState.targetZoom * factor, 0.52, 1.65);
    },
    { passive: false }
  );

  function resetCameraView() {
    viewState.targetYaw = 0.0;
    viewState.targetPitch = 0.05;
    viewState.targetZoom = 1.0;
  }

  resetViewBtn.addEventListener("click", resetCameraView);

  // ------------------------------------------------------------------------
  // Flujo del Sobre -> Transición -> Despliegue del Ramo
  // ------------------------------------------------------------------------
  let isOpened = false;
  let bloomStarted = false;
  let revealProgress = 0.0;
  let bloomStartTime = 0.0;
  const BLOOM_DURATION_SEC = 4.0;

  function startBloom() {
    bloomStarted = true;
    bloomStartTime = performance.now() * 0.001;
  }

  function openEnvelope() {
    if (isOpened) return;
    isOpened = true;
    envelopeBtn.classList.add("is-opening");

    window.setTimeout(() => {
      envelopeStage.classList.add("is-hidden");
      bouquetUI.classList.add("is-visible");
      bouquetUI.setAttribute("aria-hidden", "false");
      if (bouquetState.ready && !bloomStarted) {
        startBloom();
      }
    }, 3400);
  }

  function replayEnvelope() {
    isOpened = false;
    bloomStarted = false;
    revealProgress = 0.0;
    resetCameraView();
    bouquetUI.classList.remove("is-visible");
    bouquetUI.setAttribute("aria-hidden", "true");
    envelopeBtn.classList.remove("is-opening");
    envelopeStage.classList.remove("is-hidden");
  }

  envelopeBtn.addEventListener("click", openEnvelope);
  replayBtn.addEventListener("click", replayEnvelope);

  // ------------------------------------------------------------------------
  // Bucle principal de renderizado WebGL
  // ------------------------------------------------------------------------
  let activeAttribLocs = [];

  function bindBufferAttributes(buffer, strideBytes, specs) {
    for (const oldLoc of activeAttribLocs) {
      gl.disableVertexAttribArray(oldLoc);
    }
    activeAttribLocs = [];
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    for (const s of specs) {
      if (s.loc < 0) continue;
      gl.enableVertexAttribArray(s.loc);
      gl.vertexAttribPointer(s.loc, s.size, gl.FLOAT, false, strideBytes, s.offset);
      activeAttribLocs.push(s.loc);
    }
  }

  function render(nowMs) {
    const time = nowMs * 0.001;

    if (bloomStarted && revealProgress < 1.0) {
      const elapsed = Math.max(0.0, time - bloomStartTime);
      const t = clamp(elapsed / BLOOM_DURATION_SEC, 0.0, 1.0);
      revealProgress = 1.0 - Math.pow(1.0 - t, 3.0);
    }

    const autoYaw = isOpened && !viewState.dragging ? Math.sin(time * 0.24) * 0.13 : 0.0;
    const parallaxX = isOpened && !viewState.dragging ? viewState.hoverX * 0.05 : 0.0;
    const parallaxY = isOpened && !viewState.dragging ? viewState.hoverY * 0.035 : 0.0;

    viewState.yaw += (viewState.targetYaw - viewState.yaw) * 0.08;
    viewState.pitch += (viewState.targetPitch - viewState.pitch) * 0.08;
    viewState.zoom += (viewState.targetZoom - viewState.zoom) * 0.09;

    const proj = mat4Perspective((42 * Math.PI) / 180, viewState.aspect, 0.1, 30.0);
    const camDist = viewState.baseCamDist * viewState.zoom;
    const verticalOffset = viewState.aspect < 0.85 ? -0.14 : -0.02;
    const view = mat4Translate(0.0, verticalOffset, -camDist);

    const rotY = mat4RotateY(viewState.yaw + autoYaw + parallaxX);
    const rotX = mat4RotateX(viewState.pitch + parallaxY);
    const recenter = mat4Translate(
      -bouquetState.center[0],
      -bouquetState.center[1] * 0.55,
      -bouquetState.center[2] * 0.5
    );
    const model = mat4Multiply(mat4Multiply(rotX, rotY), recenter);
    const pointScale = 0.0108 * viewState.height;

    gl.clearColor(0.0, 0.0, 0.0, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);

    // 1. Partículas flotantes de ambiente
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.useProgram(progAmbient);
    gl.uniformMatrix4fv(locAmbient.u.uProj, false, proj);
    gl.uniformMatrix4fv(locAmbient.u.uView, false, view);
    gl.uniform1f(locAmbient.u.uTime, time);
    gl.uniform1f(locAmbient.u.uReveal, revealProgress);
    gl.uniform1f(locAmbient.u.uPointScale, pointScale);
    bindBufferAttributes(ambientBuffer, 7 * 4, [
      { loc: locAmbient.a.aPos, size: 3, offset: 0 },
      { loc: locAmbient.a.aCol, size: 3, offset: 12 },
      { loc: locAmbient.a.aPhase, size: 1, offset: 24 },
    ]);
    gl.drawArrays(gl.POINTS, 0, AMBIENT_COUNT);

    if (bouquetState.ready && revealProgress > 0.002) {
      // 2. Malla botánica fotorrealista con profundidad real
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(progMesh);
      gl.uniformMatrix4fv(locMesh.u.uProj, false, proj);
      gl.uniformMatrix4fv(locMesh.u.uView, false, view);
      gl.uniformMatrix4fv(locMesh.u.uModel, false, model);
      gl.uniform1f(locMesh.u.uTime, time);
      gl.uniform1f(locMesh.u.uReveal, revealProgress);
      bindBufferAttributes(bouquetState.meshVertBuffer, bouquetState.meshStrideBytes, [
        { loc: locMesh.a.aPos, size: 3, offset: 0 },
        { loc: locMesh.a.aNorm, size: 3, offset: 12 },
        { loc: locMesh.a.aUV, size: 2, offset: 24 },
        { loc: locMesh.a.aPartType, size: 1, offset: 32 },
        { loc: locMesh.a.aVariant, size: 1, offset: 36 },
        { loc: locMesh.a.aSway, size: 1, offset: 40 },
      ]);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bouquetState.meshIdxBuffer);
      gl.drawElements(gl.TRIANGLES, bouquetState.meshIdxCount, bouquetState.meshIdxType, 0);

      // 3. Puntos luminosos sutiles sobre la superficie (PTS)
      gl.depthMask(false);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.useProgram(progPoints);
      gl.uniformMatrix4fv(locPoints.u.uProj, false, proj);
      gl.uniformMatrix4fv(locPoints.u.uView, false, view);
      gl.uniformMatrix4fv(locPoints.u.uModel, false, model);
      gl.uniform1f(locPoints.u.uTime, time);
      gl.uniform1f(locPoints.u.uReveal, revealProgress);
      gl.uniform1f(locPoints.u.uPointScale, pointScale);
      bindBufferAttributes(bouquetState.ptsBuffer, bouquetState.ptsStrideBytes, [
        { loc: locPoints.a.aPos, size: 3, offset: 0 },
        { loc: locPoints.a.aCol, size: 3, offset: 12 },
        { loc: locPoints.a.aNorm, size: 3, offset: 24 },
        { loc: locPoints.a.aSize, size: 1, offset: 36 },
        { loc: locPoints.a.aSway, size: 1, offset: 40 },
      ]);
      gl.drawArrays(gl.POINTS, 0, bouquetState.ptsCount);

      // 4. Líneas de conexión orgánica (CONN)
      gl.useProgram(progConn);
      gl.uniformMatrix4fv(locConn.u.uProj, false, proj);
      gl.uniformMatrix4fv(locConn.u.uView, false, view);
      gl.uniformMatrix4fv(locConn.u.uModel, false, model);
      gl.uniform1f(locConn.u.uTime, time);
      gl.uniform1f(locConn.u.uReveal, revealProgress);
      bindBufferAttributes(bouquetState.connBuffer, bouquetState.connStrideBytes, [
        { loc: locConn.a.aPos, size: 3, offset: 0 },
        { loc: locConn.a.aCol, size: 3, offset: 12 },
        { loc: locConn.a.aAlpha, size: 1, offset: 24 },
        { loc: locConn.a.aSway, size: 1, offset: 28 },
      ]);
      gl.drawArrays(gl.LINES, 0, bouquetState.connCount);

      // 5. Filamentos aterciopelados en bordes y anteras (HAIR)
      gl.useProgram(progHairs);
      gl.uniformMatrix4fv(locHairs.u.uProj, false, proj);
      gl.uniformMatrix4fv(locHairs.u.uView, false, view);
      gl.uniformMatrix4fv(locHairs.u.uModel, false, model);
      gl.uniform1f(locHairs.u.uTime, time);
      gl.uniform1f(locHairs.u.uReveal, revealProgress);
      bindBufferAttributes(bouquetState.hairsBuffer, bouquetState.hairsStrideBytes, [
        { loc: locHairs.a.aPos, size: 3, offset: 0 },
        { loc: locHairs.a.aCol, size: 3, offset: 12 },
        { loc: locHairs.a.aAlpha, size: 1, offset: 24 },
        { loc: locHairs.a.aSway, size: 1, offset: 28 },
        { loc: locHairs.a.aTip, size: 1, offset: 32 },
      ]);
      gl.drawArrays(gl.LINES, 0, bouquetState.hairsCount);
    }

    gl.depthMask(true);
    requestAnimationFrame(render);
  }

  loadGeometry();
  requestAnimationFrame(render);
})();
