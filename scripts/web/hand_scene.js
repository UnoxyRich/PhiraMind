"use strict";
// Real geometry above a planar video. The film stays in a native <video>
// element so a local file can be viewed without a server or WebGL readback.
globalThis.HandStage = (() => {
  const T = globalThis.PM3,
    { Vector3: V, Matrix4: M } = T;
  const PI = Math.PI,
    deg = PI / 180;
  const color = ["#b29cff", "#5bf1c0"];
  function rounded(w, h, r) {
    const a = w / 2,
      b = h / 2,
      s = new T.Shape();
    s.moveTo(-a + r, -b);
    s.lineTo(a - r, -b);
    s.absarc(a - r, -b + r, r, -PI / 2, 0, false);
    s.lineTo(a, b - r);
    s.absarc(a - r, b - r, r, 0, PI / 2, false);
    s.lineTo(-a + r, b);
    s.absarc(-a + r, b - r, r, PI / 2, PI, false);
    s.lineTo(-a, -b + r);
    s.absarc(-a + r, -b + r, r, PI, PI * 1.5, false);
    s.closePath();
    return s;
  }

  function solid(parent, g, m, x = 0, y = 0, z = 0) {
    const part = new T.Mesh(g, m);
    part.position.set(x, y, z);
    parent.add(part);
    return part;
  }

  function body(parent, w, h, r, z, depth, bevel, material) {
    const shape = rounded(w - 2 * bevel, h - 2 * bevel, r - bevel);
    const geometry = new T.ExtrudeGeometry(shape, {
      depth: depth - 2 * bevel,
      curveSegments: 14,
      bevelEnabled: bevel > 0,
      bevelSize: bevel,
      bevelThickness: bevel,
      bevelSegments: 4,
    });
    return solid(parent, geometry, material, 0, 0, z + bevel);
  }

  function material(color, metalness = 0.02, roughness = 0.56) {
    return new T.MeshStandardMaterial({ color, metalness, roughness });
  }

  function device(parent, w, h) {
    const metal = material(0x858da5, 0.84, 0.26),
      band = material(0x252933, 0.76, 0.31);
    const dark = material(0x050711, 0.11, 0.38),
      edge = material(0x404452, 0.55, 0.26);
    const frame = body(parent, w + 11.7, h + 11.7, 9.9, -7.7, 6.73, 0.91, metal);
    frame.castShadow = true;
    body(parent, w + 11.64, h + 11.64, 9.86, -2.8, 1.58, 0.23, band);
    body(parent, w + 11.38, h + 11.38, 9.76, -1.43, 1.06, 0.32, edge);
    body(parent, w + 10.9, h + 10.9, 9.48, -1.06, 0.99, 0.35, dark);
    const mat = new T.MeshStandardMaterial({ color: 0x050812, roughness: 0.16, metalness: 0.15 });
    const hole = new T.ShaderMaterial({
      blending: T.NoBlending,
      transparent: false,
      vertexShader: "void main(){gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
      fragmentShader: "void main(){gl_FragColor=vec4(0.);}",
    });
    const window = solid(parent, new T.ShapeGeometry(rounded(w, h, 4.4), 18), hole, 0, 0, 0.001);
    // Cut the opening before the hands. Depth still shields the camera
    // from the interior of the tablet, including during near-horizontal orbits.
    window.renderOrder = 3;
    solid(parent, new T.CircleGeometry(1.17, 40), band, 0, h / 2 + 2.7, -0.035);
    solid(parent, new T.CircleGeometry(0.88, 40), mat, 0, h / 2 + 2.7, -0.022);
    solid(parent, new T.CircleGeometry(0.43, 32), material(0x34436b, 0.41, 0.18), 0, h / 2 + 2.7, -0.013);
    const key = (x, y, width, height) => {
      solid(parent, new T.RoundedBoxGeometry(width, height, 2.26, 4, 0.86), metal, x, y, -4.43);
    };
    key(w / 2 + 5.95, h * 0.25, 1.18, 12.6);
    for (const u of [-w * 0.38, -w * 0.38 + 12.85]) key(u, h / 2 + 5.95, 11.2, 1.18);
    for (const end of [-1, 1]) {
      for (const side of [-1, 1])
        for (let k = 0; k < 10; k++) {
          const port = solid(
            parent,
            new T.CircleGeometry(0.49, 12),
            dark,
            side * (w / 2 + 5.88),
            end * (h * 0.36 - 1.71 * k),
            -4.63,
          );
          port.rotation.y = (PI / 2) * side;
        }
      const line = solid(
        parent,
        new T.PlaneGeometry(0.46, 4.96),
        band,
        end * (w / 2 - 10.4),
        -h / 2 - 5.88,
        -4.58,
      );
      line.rotation.x = PI * 0.5;
    }
    const port = solid(parent, new T.ShapeGeometry(rounded(8.45, 2.44, 1.2)), dark, w / 2 + 5.895, 0, -4.26);
    port.rotation.set(PI / 2, PI / 2, 0, "ZXY");
    const glint = new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      vertexShader:
        "varying vec3 pos;void main(){pos=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
      fragmentShader: `varying vec3 pos;
      void main(){
        float shine=smoothstep(.22,.98,(-pos.x*.78+pos.y)*.007);
        gl_FragColor=vec4(.65,.8,1.,.023+shine*.08);
      }`,
    });
    solid(parent, new T.ShapeGeometry(rounded(w, h, 4.4), 18), glint, 0, 0, 0.045).renderOrder = 5;
  }

  const matVertex = `varying vec3 w;
    void main(){ vec4 p=modelMatrix*vec4(position,1.0);w=p.xyz;gl_Position=projectionMatrix*viewMatrix*p; }`;
  const matFragment = `varying vec3 w;
  uniform vec2 tablet;
  float rnd(vec2 p){
    vec3 a=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    a+=dot(a,a.yzx+33.33);return fract((a.x+a.y)*a.z);
  }
  float weave(vec2 p){
    vec2 lattice=p*vec2(5.8,4.1);
    vec2 v=fract(lattice);
    float thread=.5+.5*cos((v.x+v.y)*6.283185);
    float fade=1.-smoothstep(.22,.87,length(fwidth(lattice)));
    return mix(0.,(thread-.5)*.03,fade);
  }
  void main(){
    vec2 p=w.xy;
    float d=length(p*vec2(.85,1.));
    vec3 base=vec3(.067,.078,.111);
    base+=vec3(.078,.086,.111)*exp(-d*d*.000023);
    vec2 l=p-vec2(-147.,62.);
    base+=vec3(.053,.035,.094)*exp(-dot(l,l)*.000033);
    vec2 a=p-vec2(125.,80.);
    base+=vec3(.015,.059,.052)*exp(-dot(a,a)*.000041);
    base+=weave(p)+.018*(rnd(floor(gl_FragCoord.xy))-.5);
    vec2 q=abs(p-vec2(1.7,-3.7))-tablet+vec2(10.);
    float gap=length(max(q,vec2(0.)))+min(max(q.x,q.y),0.)-10.;
    base*=.24+.76*(1.-exp(-max(gap,0.)*.141));
    gl_FragColor=vec4(base,1.);
  }`;

  function light(scene) {
    const key = new T.DirectionalLight(0xffefdc, 1.8);
    key.position.set(-109, 106, 254);
    key.castShadow = true;
    key.shadow.mapSize.set(1536, 1536);
    key.shadow.bias = -0.000225;
    key.shadow.normalBias = 0.53;
    key.shadow.radius = 4;
    key.target.position.set(0, -44, 0);
    Object.assign(key.shadow.camera, { left: -207, right: 207, top: 171, bottom: -171, near: 45, far: 570 });
    key.shadow.camera.updateProjectionMatrix();
    scene.add(key.target, key);
    const rim = new T.DirectionalLight(0xd6f4ff, 1.37);
    rim.position.set(141, 102, 85);
    const edge = new T.DirectionalLight(0xb9adff, 0.48);
    edge.position.set(-142, -40, 22);
    scene.add(rim, edge, new T.HemisphereLight(0xfff4f3, 0x936e72, 0.68));
  }

  function surfaceMat(nail, blockers) {
    const mat = new T.MeshStandardMaterial({
      vertexColors: true,
      roughness: nail ? 0.295 : 0.51,
      metalness: 0,
      side: nail ? T.DoubleSide : T.FrontSide,
      envMapIntensity: nail ? 0.42 : 0.2,
    });
    mat.customProgramCacheKey = () => (nail ? "nail" : "skin");
    mat.onBeforeCompile = (shader) => {
      // Approximate the solid angle of neighboring pads and knuckles in the
      // outward-facing hemisphere. Compute per vertex, before rasterization.
      // Unlike painted shadows this follows the fingers as they spread.
      shader.uniforms.blockers = { value: blockers };
      const varyings = "varying vec3 pRest; varying vec3 pWorld; varying float cover;\n";
      shader.vertexShader =
        varyings +
        "uniform vec4 blockers[20];\n" +
        shader.vertexShader.replace(
          "#include <project_vertex>",
          `pRest=position;
          pWorld=(modelMatrix*vec4(transformed,1.)).xyz;
          vec3 surf=inverseTransformDirection(transformedNormal,viewMatrix);
          cover=0.;
          for(int b=0;b<20;b++) {
            vec3 ray=blockers[b].xyz-pWorld;
            float radius=blockers[b].w;
            float invD=inversesqrt(1.+dot(ray,ray));
            float cap=radius*invD;
            float cosine=max(0.,dot(ray,surf)*invD+.22*cap);
            cover+=cosine*cap*cap*smoothstep(.10,.42,cap);
          }
          cover=1.-exp(-cover*1.2);
          #include <project_vertex>`,
        );
      shader.fragmentShader =
        varyings +
        `float hashSkin(vec3 p){
          p=fract(p*vec3(.1031,.1030,.0973));
          p+=dot(p,p.yzx+33.33);
          return fract((p.x+p.y)*p.z);
        }
        float skinNoise(vec3 p) {
          vec3 a=floor(p);
          vec3 u=fract(p);
          u=u*u*(3.-2.*u);
          vec3 k=vec3(1.,0.,0.);
          vec2 x0=vec2(hashSkin(a),hashSkin(a+k.yyx));
          vec2 x1=vec2(hashSkin(a+k),hashSkin(a+k+k.yyx));
          vec2 x2=vec2(hashSkin(a+k.yxy),hashSkin(a+k.yxy+k.yyx));
          vec2 x3=vec2(hashSkin(a+k+k.yxy),hashSkin(a+1.));
          vec2 slices=mix(mix(x0,x1,u.x),mix(x2,x3,u.x),u.y);
          return mix(slices.x,slices.y,u.z)-.5;
        }\n` +
        shader.fragmentShader
          .replace(
            "#include <color_fragment>",
            `
        #include <color_fragment>
        float edge=1.-smoothstep(4.,22.,pWorld.z);
        float footprint=length(fwidth(pRest));
        float pore=skinNoise(pRest*3.4)*(1.-smoothstep(.17,.74,footprint));
        float flush=skinNoise(pRest*.36)+.55*skinNoise(pRest*1.21);
        diffuseColor.rgb*=vec3(.89,.93,1.0)*(1.+pore*.064+flush*vec3(.017,.055,.065));
        diffuseColor.rgb*=mix(vec3(1.),vec3(1.11,.87,.86),edge);
        `,
          )
          .replace(
            "#include <roughnessmap_fragment>",
            `#include <roughnessmap_fragment>
             roughnessFactor+=.08*pore+.035*flush;`,
          )
          .replace(
            "#include <normal_fragment_maps>",
            `#include <normal_fragment_maps>
             normal=normalize(normal - ${nail ? ".012" : ".082"}*vec3(dFdx(pore),dFdy(pore),0.));`,
          )
          .replace(
            "#include <opaque_fragment>",
            `
        float softRim=pow(clamp(1.-abs(dot(normal,normalize(vViewPosition))),0.,1.),3.);
        outgoingLight+=vec3(.018,.009,.01)+softRim*vec3(.098,.044,.035);
        outgoingLight*=1.-vec3(.45,.56,.61)*cover;
        #include <opaque_fragment>`,
          );
    };
    return mat;
  }

  // Contact shadows remain visible on the projected movie. Use a soft
  // geometric patch near each pad in addition to the directional shadow.
  function shade() {
    return new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: { strength: { value: 0.7 } },
      vertexShader:
        "varying vec2 v; void main(){v=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
      fragmentShader: `varying vec2 v;uniform float strength;
      void main(){float a=length((v-.5)*2.);gl_FragColor=vec4(.005,.008,.028,strength*pow(max(1.-a*a,0.),2.8));}`,
    });
  }

  function padLight(s, c) {
    const gl = new T.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: {
        shade: { value: new T.Vector3(...(c ? [0.31, 1, 0.8] : [0.74, 0.63, 1])) },
        life: { value: 0 },
        fade: { value: 0 },
        limited: { value: false },
      },
      vertexShader:
        "varying vec2 p;void main(){p=uv*2.-1.;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
      fragmentShader: `varying vec2 p;uniform vec3 shade;uniform float life;uniform float fade;uniform bool limited;
      void main(){
        float r=length(p);
        float ring=1.-smoothstep(.016,.046,abs(r-.464));
        if (limited) {
          float dash=smoothstep(-.44,-.1,sin(10.*atan(p.y,p.x)));
          gl_FragColor=vec4(1.,.76,.34,ring*dash);
          return;
        }
        float wave=abs(r-(.39+life*.54));
        float strength=.9*ring+(.45*(1.-smoothstep(.009,.022,wave)))*(1.-life);
        float core=exp(-6.*r*r);
        gl_FragColor=vec4(mix(shade,vec3(1.),ring*.25),clamp(strength+core*.82,0.,1.)*fade);
      }`,
    });
    const ring = solid(s, new T.PlaneGeometry(42, 42), gl);
    ring.renderOrder = 7;
    const shadow = solid(s, new T.PlaneGeometry(1, 1), shade());
    shadow.renderOrder = 5;
    return { ring, shadow };
  }

  function skeleton(parent, c) {
    const group = new T.Group();
    const m = new T.MeshBasicMaterial({
      color: c,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      opacity: 0.92,
    });
    const balls = new T.InstancedMesh(new T.SphereGeometry(1.74, 16, 12), m, 22);
    const rods = new T.InstancedMesh(new T.CylinderGeometry(0.73, 0.74, 1, 9), m, 28);
    balls.renderOrder = 19;
    rods.renderOrder = 18;
    group.add(balls, rods);
    parent.add(group);
    rods.frustumCulled = balls.frustumCulled = false;
    const obj = new T.Object3D(),
      y = new V(0, 1, 0);
    function place(state) {
      let n = 0;
      const p = state.pos.map((v) => new V(v.x * state.sign, v.y, v.z));
      const stick = (a, b) => {
        const dir = p[b].clone().sub(p[a]);
        obj.scale.set(1, dir.length(), 1);
        obj.quaternion.setFromUnitVectors(y, dir.normalize());
        obj.position.copy(p[a]).lerp(p[b], 0.5);
        obj.updateMatrix();
        rods.setMatrixAt(n++, obj.matrix);
      };
      for (let j = 0; j < p.length; j++) {
        balls.setMatrixAt(j, new M().makeTranslation(p[j].x, p[j].y, p[j].z));
        if (j >= 2) {
          if ((j - 2) % 4 === 0) {
            stick(0, j);
            if (j > 2 && j < 18) stick(j - 4, j);
          } else stick(j - 1, j);
        }
      }
      rods.count = n;
      balls.instanceMatrix.needsUpdate = true;
      rods.instanceMatrix.needsUpdate = true;
    }
    return { group, place };
  }

  const views = {
    player: [-12, 72, 0.985],
    overhead: [0, 89.9, 0.98],
    profile: [66, 17, 1.12],
    front: [167, 40, 1.015],
  };
  const clamp = (n, a, b) => Math.max(a, Math.min(b, n));
  class Stage {
    constructor(canvas, film, model) {
      this.canvas = canvas;
      this.film = film;
      const r = (this.renderer = new T.WebGLRenderer({
        canvas,
        alpha: true,
        antialias: true,
        powerPreference: "high-performance",
        preserveDrawingBuffer: false,
      }));
      r.shadowMap.enabled = true;
      r.shadowMap.type = T.PCFShadowMap;
      r.setClearColor(0, 0);
      r.setPixelRatio(Math.min(devicePixelRatio, 2));
      const s = (this.scene = new T.Scene());
      this.cam = new T.PerspectiveCamera(30, 1, 0.8, 2900);
      this.cam.up.set(0, 0, 1);
      const pm = new T.PMREMGenerator(r);
      const room = new T.RoomEnvironment();
      s.environmentIntensity = 0.092;
      s.environment = pm.fromScene(room, 0.055).texture;
      room.dispose();
      pm.dispose();
      light(s);
      this.blockers = Array.from({ length: 20 }, () => new T.Vector4());
      this.skin = [surfaceMat(false, this.blockers), surfaceMat(true, this.blockers)];
      this.hands = [HandModel.make(model, -1, this.skin), HandModel.make(model, 1, this.skin)];
      this.boneViews = color.map((c) => skeleton(s, c));
      this.focus = -1;
      this.focusRing = solid(
        s,
        new T.RingGeometry(3.4, 4.15, 40),
        new T.MeshBasicMaterial({ color: 0xf7f9ff, transparent: true, depthTest: false, depthWrite: false }),
      );
      this.focusRing.renderOrder = 21;
      this.focusRing.visible = false;
      this.handShadows = [];
      for (const hand of this.hands) {
        s.add(hand.group);
        const shadow = solid(s, new T.PlaneGeometry(145, 223), shade());
        shadow.renderOrder = 4;
        this.handShadows.push(shadow);
      }
      this.pads = Array.from({ length: 8 }, (_, i) => padLight(s, i % 2));
      this.table = solid(
        s,
        new T.PlaneGeometry(5000, 5000),
        new T.ShaderMaterial({
          vertexShader: matVertex,
          fragmentShader: matFragment,
          uniforms: { tablet: { value: new T.Vector2(110, 66) } },
        }),
        0,
        0,
        -7.79,
      );
      this.table.renderOrder = -1;
      const cast = solid(
        s,
        new T.PlaneGeometry(1250, 1250),
        new T.ShadowMaterial({
          opacity: 0.33,
          transparent: true,
          depthWrite: false,
          color: 0x01040f,
        }),
        0,
        0,
        0.09,
      );
      cast.receiveShadow = true;
      cast.renderOrder = 5;
      this.cast = cast;
      this.case = new T.Group();
      s.add(this.case);
      this.show = true;
      this.mode("solid");
      this.view("player");
      this.offset = [0, 0];
      this.attach();
    }
    load(sim) {
      this.sim = sim;
      this.case.traverse((x) => {
        x.geometry?.dispose();
        x.material?.dispose();
      });
      this.case.clear();
      device(this.case, sim.display, sim.height);
      this.table.material.uniforms.tablet.value.set(sim.display * 0.5 + 5.85, sim.height * 0.5 + 5.85);
      this.state = null;
      this.film.style.width = "960px";
      this.film.style.height = (960 * sim.height) / sim.display + "px";
      this.resize();
    }
    view(key) {
      [this.az, this.el, this.zoom] = views[key];
      this.offset = [0, 0];
      this.position();
    }
    mode(mode) {
      const x = mode === "xray";
      for (const view of this.boneViews) view.group.visible = x;
      for (const hand of this.hands) hand.group.visible = mode !== "off";
      for (const m of this.skin) {
        m.transparent = x;
        m.opacity = x ? 0.245 : 1;
        m.depthWrite = !x;
        m.needsUpdate = true;
      }
      this.cast.visible = mode === "solid";
      this.style = mode;
      if (this.state) this.frame(this.t, this.state);
    }
    resize() {
      const w = this.canvas.clientWidth || 1,
        h = this.canvas.clientHeight || 1;
      this.W = w;
      this.H = h;
      this.renderer.setSize(w, h, false);
      this.cam.aspect = w / h;
      this.cam.updateProjectionMatrix();
      this.position();
    }
    position() {
      if (!this.sim) return;
      const { display: w, height: h } = this.sim;
      const aspect = this.cam.aspect,
        az = this.az * deg,
        el = this.el * deg;
      const extent = Math.max(h + 98, (w + 96) / aspect);
      const distance = extent / (2 * Math.tan(this.cam.fov * deg * 0.5) * this.zoom);
      const horizontal = distance * Math.cos(el);
      const focus = new V(this.offset[0], -29 + this.offset[1], 9);
      this.cam.position
        .set(Math.sin(az) * horizontal, -Math.cos(az) * horizontal, distance * Math.sin(el))
        .add(focus);
      this.cam.lookAt(focus);
      this.cam.updateMatrixWorld(true);
      // Project native CSS pixels with the same homogeneous transform as the
      // glass. This remains valid through pan, zoom and arbitrary yaw.
      const mv = new M().multiplyMatrices(this.cam.projectionMatrix, this.cam.matrixWorldInverse);
      const fit = new M().makeScale(w / 960, -w / 960, 1).setPosition(-w / 2, h / 2, 0);
      const vp = new M().set(
        this.W / 2,
        0,
        0,
        this.W / 2,
        0,
        -this.H / 2,
        0,
        this.H / 2,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        1,
      );
      const m = vp.multiply(mv).multiply(fit).elements;
      m[2] = 0;
      m[6] = 0;
      m[10] = 1;
      m[14] = 0;
      this.film.style.transform = "matrix3d(" + m.map((x) => x.toFixed(10)).join(",") + ")";
      this.draw();
    }
    adjust(delta) {
      this.zoom = clamp(this.zoom * delta, 0.64, 3.4);
      this.position();
    }
    attach() {
      const c = this.canvas;
      const down = new Map();
      let gap = 0;
      const separation = () => {
        const [a, b] = down.values();
        return Math.hypot(a.x - b.x, a.y - b.y);
      };
      c.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 && e.button !== 2) return;
        c.setPointerCapture(e.pointerId);
        down.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (down.size === 2) gap = separation();
        c.classList.add("moving");
      });
      c.addEventListener("pointermove", (e) => {
        const p = down.get(e.pointerId);
        if (!p) return;
        const dx = e.clientX - p.x,
          dy = e.clientY - p.y;
        p.x = e.clientX;
        p.y = e.clientY;
        if (down.size > 1) {
          const d = separation();
          if (gap > 2 && d > 2) this.adjust(d / gap);
          gap = d;
        } else if (e.shiftKey || e.buttons === 2) {
          const a = this.az * deg,
            f = 0.33 / this.zoom;
          this.offset[0] = clamp(this.offset[0] - f * (dx * Math.cos(a) + dy * Math.sin(a)), -130, 130);
          this.offset[1] = clamp(this.offset[1] - f * (dx * Math.sin(a) - dy * Math.cos(a)), -150, 125);
        } else {
          this.az -= dx * 0.33;
          this.el = clamp(this.el + dy * 0.26, 9, 89.9);
        }
        this.onOrbit?.();
        this.position();
      });
      const end = (e) => {
        down.delete(e.pointerId);
        if (!down.size) c.classList.remove("moving");
      };
      for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) c.addEventListener(type, end);
      c.oncontextmenu = (e) => e.preventDefault();
      c.addEventListener(
        "wheel",
        (e) => {
          e.preventDefault();
          this.adjust(Math.exp(-clamp(e.deltaY, -90, 90) * (e.ctrlKey ? 0.011 : 0.0017)));
        },
        { passive: false },
      );
      c.ondblclick = () => this.onReset?.();
    }
    frame(t, states = this.sim.pose(t)) {
      this.t = t;
      this.state = states;
      this.focusRing.visible = this.style === "xray" && this.focus >= 0;
      if (this.focusRing.visible) {
        const side = states[this.focus % 2];
        const pt = side.pads[this.focus >> 1].point;
        this.focusRing.position.set(pt.x * side.sign, pt.y, pt.z);
        this.focusRing.quaternion.copy(this.cam.quaternion);
      }
      for (const [i, s] of states.entries()) {
        this.hands[i].apply(s);
        for (let j = 0; j < 5; j++) {
          const base = i * 10 + j * 2;
          const knuckle = s.pos[3 + j * 4],
            tip = s.pos[5 + j * 4];
          const size = s.pads[j]?.r ?? 6.9;
          this.blockers[base].set(s.sign * knuckle.x, knuckle.y, knuckle.z, size + 1.7);
          this.blockers[base + 1].set(s.sign * tip.x, tip.y, tip.z, size);
        }
        if (this.style === "xray") this.boneViews[i].place(s);
        const shade = this.handShadows[i];
        shade.visible = this.style === "solid";
        shade.position.set(s.pos[0].x * s.sign, s.pos[0].y + 15, 0.14);
        shade.material.uniforms.strength.value = 0.48;
        for (const [j, a] of s.pads.entries()) {
          const { ring, shadow } = this.pads[i + 2 * j];
          const x = a.point.x * s.sign,
            y = a.point.y,
            d = Math.max(0, a.point.z - a.r);
          const size = 25 + d * 1.6;
          shadow.visible = this.style === "solid";
          shadow.position.set(x + 0.4, y - 0.5, 0.19);
          shadow.scale.set(size, size, 1);
          shadow.material.uniforms.strength.value = 0.68 * Math.exp(-0.106 * d);
          ring.visible = Boolean(a.down) && this.show;
          if (ring.visible) {
            const time = (t - a.down.time) / 0.22;
            ring.position.set(a.goal.x * s.sign, a.goal.y, 0.27);
            ring.material.uniforms.life.value = clamp(time, 0, 1);
            ring.material.uniforms.fade.value = 1;
            ring.material.uniforms.limited.value = a.limited;
          }
        }
      }
      this.draw();
      return states;
    }
    draw() {
      if (this.state) this.renderer.render(this.scene, this.cam);
    }
  }
  return Stage;
})();
