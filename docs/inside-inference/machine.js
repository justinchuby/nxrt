// Spatial exhibits share a camera, selecting geometry and a material vocabulary.
// Every other page uses readable source and the contract check instead.
import * as T from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { diffuse } from './diffusion.js'
export const supported = new Set([
  'inside',
  'architecture',
  'pages',
  'fork',
  'layout',
  'diffusion',
  'placement',
  'offload',
  'fusion',
  'parallel',
  'batching',
  'speculate',
])
const colors = ['#417b80', '#6483a4', '#aa7952', '#8a779c']
const metal = '#596263',
  silver = '#abb3b0',
  gold = '#b28749',
  ink = '#26484c'
const V = (...p) => new T.Vector3(...p)
const reduce = matchMedia('(prefers-reduced-motion: reduce)')
export function exhibit(host) {
  const root = host.querySelector('#scene'),
    lab = host.querySelector('#lab')
  let renderer
  try {
    renderer = new T.WebGLRenderer({ antialias: true, alpha: true })
  } catch {
    root.textContent = '3D requires WebGL 2. Choose Read contract for the complete example.'
    return { show() {}, scale() {}, reset() {} }
  }
  renderer.setPixelRatio(Math.min(2, devicePixelRatio))
  root.append(renderer.domElement)
  const camera = new T.OrthographicCamera(-5, 5, 5, -5, 0.01, 100),
    scene = new T.Scene()
  const world = new T.Group(),
    pick = new T.Raycaster()
  const key = new T.DirectionalLight(0xfff6e9, 2.25),
    fill = new T.DirectionalLight(0xd5eaff, 1.35)
  key.position.set(-5, 8, 2)
  fill.position.set(4, 2, -4)
  scene.add(world, key, fill, new T.HemisphereLight(0xfffaff, 0xe7ddd1, 1.52))
  let id,
    step,
    choice = 0,
    focus = 0,
    angle = 0.52,
    elev = 0.44,
    zoom = 1,
    drag,
    targets = [],
    moving = [],
    labels = [],
    started,
    last = 0,
    dirty = true
  const cache = new Map()
  function geometry(key, f) {
    if (!cache.has(key)) cache.set(key, f())
    return cache.get(key)
  }
  function add(geo, c, pos, opacity = 1, metalness = 0.23) {
    const material = new T.MeshStandardMaterial({
      color: c,
      metalness,
      roughness: 0.31,
      transparent: opacity < 1,
      opacity,
      depthWrite: opacity === 1,
    })
    const m = new T.Mesh(geo, material)
    m.position.set(...pos)
    world.add(m)
    return m
  }
  function slab(pos, w, h, d, c, alpha = 1) {
    const geo = geometry(
      [w, h, d].join(),
      () => new RoundedBoxGeometry(w, h, d, 2, Math.min(0.08, h * 0.36, w * 0.17)),
    )
    const o = add(geo, c, pos, alpha)
    if (alpha < 1) {
      const outline = new T.LineSegments(
        geometry('edge' + [w, h, d], () => new T.EdgesGeometry(new T.BoxGeometry(w, h, d))),
        new T.LineBasicMaterial({ color: c, transparent: true, opacity: 0.68 }),
      )
      o.add(outline)
    }
    return o
  }
  function disc(pos, r, h, c, alpha = 1) {
    return add(
      geometry('disc' + [r, h], () => new T.CylinderGeometry(r, r, h, 48)),
      c,
      pos,
      alpha,
    )
  }
  function bead(pos, r, c) {
    const o = add(
      geometry('orb', () => new T.SphereGeometry(1, 20, 14)),
      c,
      pos,
    )
    o.scale.setScalar(r)
    return o
  }
  function wire(points, c, r = 0.021, flow = true) {
    const curve = new T.CatmullRomCurve3(points.map((p) => V(...p)))
    const geo = new T.TubeGeometry(curve, 44, r, 8, false)
    const o = add(geo, c, [0, 0, 0])
    o.userData.transient = true
    if (flow) moving.push([curve, bead(points[0], r * 2.7, c)])
  }
  function tag(text, pos, fn) {
    const el = document.createElement('button')
    el.className = 'pin'
    el.textContent = text
    if (fn) el.onclick = fn
    else el.disabled = true
    root.append(el)
    labels.push([el, V(...pos)])
  }
  function sensitive(obj, fn) {
    targets.push(obj)
    obj.userData.click = fn
    return obj
  }
  function controls(options, detail) {
    lab.replaceChildren()
    options.forEach((name, i) => {
      const b = document.createElement('button')
      b.className = i === choice ? 'chosen' : ''
      b.textContent = name
      b.onclick = () => {
        choice = i
        build()
      }
      lab.append(b)
    })
    const out = document.createElement('output')
    out.textContent = detail
    lab.append(out)
  }
  function select(i) {
    focus = i
    build()
  }
  function silicon(x, y, z, n, c, size = 1.55) {
    slab([x, y, z], size, 0.16, size, metal)
    slab([x, y + 0.095, z], size * 0.94, 0.05, size * 0.94, silver)
    const unit = (size * 0.82) / n
    for (let a = 0; a < n; a++)
      for (let b = 0; b < n; b++)
        slab(
          [x + (a - (n - 1) / 2) * unit, y + 0.15, z + (b - (n - 1) / 2) * unit],
          unit * 0.91,
          0.055,
          unit * 0.91,
          (a + b) % 3 ? c : ink,
        )
    slab([x, y + 0.205, z], size * 0.88, 0.05, size * 0.88, c, 0.23)
  }
  function stack(x, y, z, n, c, w = 1) {
    for (let k = 0; k < n; k++)
      slab([x, y + k * 0.085, z], w, 0.066, w * 0.8, k === n - 1 ? c : silver)
  }
  function machine() {
    const expanded = choice === 0,
      dy = expanded ? 1 : 0.49
    const y = -1.92 * dy
    slab([0, y - 0.16, 0], 4.92, 0.26, 4.92, metal)
    slab([0, y, 0], 4.8, 0.125, 4.8, '#bec6c2')
    for (let i = 0; i < 26; i++) {
      slab([i * 0.164 - 2.05, y + 0.074, 2.12], 0.073, 0.03, 0.32, gold)
      slab([2.1, y + 0.074, i * 0.164 - 2.05], 0.32, 0.03, 0.073, gold)
    }
    silicon(-0.93, y + 0.16, 0.72, 3, colors[0], 1.77)
    silicon(0.95, y + 0.16, 0.72, 6, colors[1], 1.77)
    for (let j = 0; j < 4; j++) stack(j * 1.02 - 1.52, y + 0.14, -1.16, 4, gold, 0.94)
    for (let i = 0; i < 4; i++)
      disc([(i % 2 ? 1 : -1) * 2.16, y + 0.11, (i < 2 ? 1 : -1) * 2.16], 0.071, 0.05, silver)
    const sy = y + 1.44 * dy
    slab([0, sy, 0], 4.6, 0.1, 4.6, '#bd985e', 0.2)
    for (let a = 0; a < 6; a++)
      for (let b = 0; b < 4; b++)
        disc(
          [(a - 2.5) * 0.6, sy + 0.14, (b - 1.5) * 0.78],
          0.21,
          0.18,
          b === 3 ? colors[0] : gold,
          0.91,
        )
    const gy = sy + 1.43 * dy
    slab([0, gy, 0], 4.6, 0.1, 4.6, colors[1], 0.22)
    const nodes = [
      [-1.55, -0.48],
      [-0.66, 0.63],
      [0.21, -0.68],
      [1.35, 0.45],
    ]
    nodes.forEach(([x, z], i) => {
      disc([x, gy + 0.15, z], 0.29, 0.15, colors[1])
      if (i)
        wire(
          [
            [...nodes[i - 1].slice(0, 1), gy + 0.15, nodes[i - 1][1]],
            [x, gy + 0.15, z],
          ],
          ink,
        )
    })
    const wy = gy + 1.35 * dy
    slab([0, wy, 0], 4.6, 0.088, 4.6, '#72a7a5', 0.21)
    const loop = Array.from({ length: 25 }, (_, i) => [
      Math.cos((i * Math.PI) / 12) * 1.42,
      wy + 0.14,
      Math.sin((i * Math.PI) / 12) * 1.06,
    ])
    wire(loop, colors[0], 0.036)
    for (let i = 0; i < 24; i += 6) disc(loop[i], 0.16, 0.1, ink)
    for (const [x, z] of [
      [-1.65, -1.55],
      [1.65, 1.55],
    ])
      wire(
        [
          [x, wy, z],
          [x, y + 0.27, z],
        ],
        colors[0],
        0.014,
      )
    if (expanded) {
      for (const [i, [text, at, target]] of [
        ['Workflow', wy, 'generate'],
        ['Graph', gy, 'fusion'],
        ['State', sy, 'pages'],
        ['Device', y, 'placement'],
      ].entries()) {
        const sign = i % 2 ? -1 : 1
        tag(text, [sign * 3.01, at, -sign * 1.65], () =>
          host.dispatchEvent(new CustomEvent('explore', { detail: target })),
        )
      }
    }
    controls(
      ['Exploded', 'Assembled'],
      'Select a layer name to follow its contract. Drag to rotate.',
    )
  }
  function memory() {
    const transpose = id === 'layout',
      fork = id === 'fork'
    const map = transpose
      ? choice === 1
        ? [0, 2, 1, 3]
        : [0, 1, 2, 3]
      : fork
        ? [0, 1, 2, choice ? 3 : 2]
        : [
            [2, 0, 3, 1],
            [0, 2, 3, 1],
            [0, 1, 2, 3],
          ][choice]
    const names = transpose && choice ? 'ACBD' : fork ? 'PQAB' : 'ABCD'
    const x = (i) => (i - 1.5) * 1.55
    slab([0, -1.66, 0], 6.66, 0.19, 2.18, metal)
    slab([0, -1.52, 0], 6.55, 0.09, 2.07, silver)
    for (let i = 0; i < 4; i++) {
      const j = map[i],
        c = colors[(names.charCodeAt(i) - 65) % 4],
        f = i === focus
      const start = [x(i), 1.31, -0.21],
        end = [x(j), -0.63, 0.16]
      const click = () => select(i)
      for (let k = 0; k < (transpose ? 1 : 5); k++) {
        const p = [x(i) + (transpose ? 0 : 0.23 * (k - 2)), 1.54, -0.21]
        sensitive(disc(p, 0.107, 0.53, f ? ink : c), click)
      }
      tag(names[i], [x(i), 2.17, -0.21], click)
      wire(
        [start, [x(i), 0.97, -0.21], [x(j), -0.22, 0.16], end],
        f ? ink : c,
        f ? 0.055 : 0.018,
        f,
      )
      if (fork && i === 3 && !choice) continue
      slab([x(j), -1.4, 0], 1.35, 0.13, 1.82, ink)
      for (let k = 0; k < 8; k++) {
        const tile = slab(
          [x(j), -1.27 + k * 0.084, 0],
          1.22,
          0.069,
          1.62,
          f ? c : k % 2 ? silver : c,
        )
        sensitive(tile, click)
      }
      tag((transpose ? 'offset ' : 'slot ') + j, [x(j), -1.75, 1.34], click)
    }
    controls(
      transpose
        ? ['Original', 'View', 'Copy']
        : fork
          ? ['Shared tail', 'Write B']
          : ['Paged', 'Relocate', 'Dense'],
      names[focus] +
        ' → ' +
        (transpose ? 'offset ' : 'physical slot ') +
        map[focus] +
        ' · ' +
        (transpose
          ? ['Strides [2, 1]', 'Strides [1, 2] · same bytes', 'New contiguous backing'][choice]
          : fork
            ? 'P and Q stay shared. A and B are tail readers.'
            : 'Select a logical block. Change the mapping and follow its KV rows.'),
    )
  }
  function tensor() {
    const v = diffuse()[choice],
      channels = v.length / 16
    focus = Math.min(focus, v.length - 1)
    for (let c = 0; c < channels; c++) {
      const y = ((channels - 1) / 2 - c) * 1.25
      slab([0, y - 0.23, 0], 3.98, 0.045, 3.98, colors[c], 0.17)
      tag(choice === 5 ? 'RGB'[c] : 'C' + c, [-2.48, y, 0])
      for (let i = 0; i < 16; i++) {
        const ix = c * 16 + i,
          val = v[ix]
        const o = bead(
          [((i % 4) - 1.5) * 0.9, y, (Math.floor(i / 4) - 1.5) * 0.9],
          0.128 + Math.min(0.22, Math.abs(val) * 0.09),
          ix === focus ? gold : val >= 0 ? colors[0] : colors[3],
        )
        sensitive(o, () => select(ix))
      }
    }
    focus = Math.min(focus, v.length - 1)
    controls(
      ['Noise', '1', '2', '3', '4', 'RGB'],
      (choice === 5 ? 'image' : 'latent') +
        '[' +
        Math.floor(focus / 16) +
        ',' +
        (Math.floor(focus / 4) % 4) +
        ',' +
        (focus % 4) +
        '] = ' +
        v[focus].toFixed(5) +
        ' · Select a sample. Radius encodes magnitude.',
    )
  }
  function device() {
    const moe = id !== 'placement',
      many = choice === 1
    const names = moe ? ['CPU', 'GPU'] : ['CPU', 'GPU', 'ANE']
    const X = (i) => (i - (names.length - 1) / 2) * (moe ? 3.45 : 2.22)
    const targets = moe
      ? [1, many ? 1 : 0]
      : [
          [1, 1, 1],
          [2, 1, 1],
          [1, 1, 1],
          [2, 0, 0],
        ][choice]
    slab([0, -1.4, 0], 7, 0.25, 2.98, metal)
    slab([0, -1.23, 0], 6.92, 0.1, 2.9, silver)
    names.forEach((name, i) => {
      if (i !== 1 || choice !== 3) silicon(X(i), -1, 0, [3, 7, 5][i], colors[i], moe ? 2.34 : 1.9)
      tag(i === 1 && choice === 3 ? 'Offline' : name, [X(i), -1.19, 1.82])
    })
    if (moe) {
      stack(-2.77, -0.76, -0.98, 13, gold, 0.87)
      if (many) {
        stack(2.73, -0.76, -0.98, 13, gold, 0.87)
        wire(
          [
            [-2.77, 0.4, -0.98],
            [0, 0.83, -0.98],
            [2.73, 0.4, -0.98],
          ],
          gold,
          0.053,
        )
      }
    }
    targets.forEach((t, i) => {
      const c = colors[t]

      const label = moe ? ['E2', 'E7'][i] : ['Text', 'Denoise', 'VAE'][i]
      const press = () => select(i)
      const count = moe ? (many ? 16 : 1) : [2, 8, 1][i]
      for (let j = 0; j < count; j++)
        sensitive(disc([X(i), 1.25 + j * 0.045, -0.28], 0.48, 0.052, c), press)
      tag(label, [X(i), 2.26, -0.28], press)
      wire(
        [
          [X(i), 1.22, -0.28],
          [X(i), 0.79, 0],
          [X(t) + 0.29 * (i - 1), -0.12, 0],
          [X(t) + 0.29 * (i - 1), -0.78, 0],
        ],
        c,
        focus === i ? 0.048 : 0.024,
      )
    })
    controls(
      moe ? ['1 row', '16 rows'] : ['GPU', 'Fast link', 'Slow link', 'No GPU'],
      moe
        ? (many
            ? 'CPU 82 · GPU 36. Stage W7 and execute on GPU.'
            : 'CPU 7 · GPU 21. Send the selected row to the host.') + ' Illustrative E7 costs.'
        : [
            'All GPU · 22 units',
            'Mixed · 20 + 1 = 21 units',
            'Mixed costs 24. Keep all work on GPU at 22.',
            'Illustrative fallback. Recheck CPU eligibility and budget.',
          ][choice],
    )
  }
  function parallel() {
    const owner = choice === 0 ? 0 : 1
    for (let rank = 0; rank < 2; rank++) {
      const x = rank ? 1.87 : -1.87
      slab([x, -1.17, 0], 3.36, 0.18, 2.7, metal)
      silicon(x, -0.95, 0.19, 6, colors[rank], 2.03)
      stack(x + 0.93, -0.77, -0.85, 9, owner === rank ? gold : silver, 0.94)
      if (!rank) stack(x - 0.96, -0.77, -0.85, 9, colors[0], 0.94)
      tag('Rank ' + rank, [x, -1.32, 1.63])
      tag('E7', [x + 0.94, 0.27, -0.85], () => {
        choice = rank
        build()
      })
    }
    tag('E2', [-2.83, 0.27, -0.85])
    disc([0, 1.62, 0], 0.37, 0.14, ink)
    tag('Token x', [0, 2.17, 0])
    wire(
      [
        [0, 1.62, 0],
        [-1.86, 1.04, 0],
        [-2.83, 0.04, -0.85],
      ],
      colors[0],
      0.045,
    )
    wire(
      [
        [0, 1.62, 0],
        [owner ? 1.94 : -0.38, 1.04, -0.13],
        [owner ? 2.8 : -0.94, 0.04, -0.85],
      ],
      gold,
      0.045,
    )
    controls(
      ['Local E7', 'Peer E7'],
      'E2 × 0.3 + E7 × 0.7 · Use only the gold replica on rank ' + owner + '.',
    )
  }
  function timeline() {
    const batch = id === 'batching',
      draft = id === 'speculate'
    const rows = batch ? ['ABC', 'AC', 'ACD'][choice] : draft ? ['ABCD', 'AB', ''][choice] : 'XY'
    if (batch || draft) {
      for (let i = 0; i < (batch ? 3 : 4); i++) {
        const x = (i - (batch ? 1 : 1.5)) * 1.53
        const label = rows[i]
        const count = batch
          ? ({ A: 5, B: 8, C: 2, D: 1 }[label] || 0) +
            (choice === 2 && label && label !== 'D' ? 1 : 0)
          : label
            ? 4
            : 0
        disc([x, -1.7, 0], 0.66, 0.12, metal)
        for (let j = 0; j < count; j++)
          disc([x, -1.5 + 0.35 * j, 0], 0.56, 0.28, colors[label.charCodeAt(0) - 65])
        tag(label || '—', [x, -1.06 + 0.35 * count, 0])
        tag((batch ? 'row ' : 'draft ') + (i + 1), [x, -1.92, 0.87])
      }
      controls(
        batch ? ['Tick t', 'Compact', 'Next'] : ['Draft', 'Accept 2', 'Reject all'],
        batch
          ? 'Height counts history steps. C retains its two steps during compaction.'
          : 'Illustrative candidate histories. Correction and RNG handling are separate.',
      )
    } else {
      const fused = choice === 1
      const count = fused ? 1 : 3
      for (let i = 0; i < count; i++) {
        const x = (i - (count - 1) / 2) * 2.37
        silicon(x, 0, 0, fused ? 6 : 3, colors[i])
        tag(fused ? 'Fused region' : ['MatMul', 'Add', 'Gelu'][i], [x, 1.1, 0])
        if (i) {
          stack(x - 1.17, -1.69, 0, 7, gold, 1.1)
          wire(
            [
              [x - 2.34, 0.18, 0],
              [x - 2, -0.67, 0.2],
              [x - 1.17, -1.11, 0],
              [x - 0.42, -0.65, 0.2],
              [x, 0.18, 0],
            ],
            gold,
          )
        }
      }
      controls(
        ['Separate', 'Fused'],
        fused
          ? 'One legal implementation keeps intermediates local.'
          : 'Two temporary materializations in this example. Select Fused to remove them.',
      )
    }
  }
  function dispose() {
    world.traverse((o) => {
      if (o.userData.transient) o.geometry.dispose()
      o.material?.dispose()
    })
    world.clear()
    labels.forEach(([b]) => b.remove())
    labels = []
    targets = []
    moving = []
  }
  function build() {
    dispose()
    if (!id) return
    if (['inside', 'architecture'].includes(id)) machine()
    else if (['pages', 'fork', 'layout'].includes(id)) memory()
    else if (id === 'diffusion') tensor()
    else if (id === 'parallel') parallel()
    else if (['placement', 'offload'].includes(id)) device()
    else timeline()
    dirty = true
  }
  function draw(now) {
    if (!id || !root.clientWidth || !root.clientHeight) return
    const w = root.clientWidth,
      h = root.clientHeight,
      home = id === 'inside' || id === 'architecture'
    const k = Math.min(w / (home ? 9.5 : 8.6), h / (home ? 8 : 6.45)) * zoom
    camera.left = -(camera.right = w / k / 2)
    camera.bottom = -(camera.top = h / k / 2)
    camera.position.set(
      Math.sin(angle) * Math.cos(elev) * 14,
      Math.sin(elev) * 14,
      Math.cos(angle) * Math.cos(elev) * 14,
    )
    camera.lookAt(0, 0, 0)
    camera.updateProjectionMatrix()
    const t = reduce.matches ? 1 : Math.min(1, (now - started) / 950)
    world.scale.y = home ? 0.48 + 0.52 * (1 - (1 - t) ** 4) : 1
    moving.forEach(([curve, ball], i) =>
      ball.position.copy(
        curve.getPointAt(((reduce.matches ? 0.42 : now * 0.00039) + i * 0.153) % 1),
      ),
    )
    renderer.render(scene, camera)
    for (const [b, v] of labels) {
      const p = v.clone().applyMatrix4(world.matrixWorld).project(camera)
      b.style.left =
        T.MathUtils.clamp(((p.x + 1) * w) / 2, b.offsetWidth / 2, w - b.offsetWidth / 2) + 'px'
      b.style.top = T.MathUtils.clamp(((1 - p.y) * h) / 2, 14, h - 14) + 'px'
    }
    dirty = false
  }
  function tick(now) {
    if (
      id &&
      now - last > 30 &&
      (dirty || (!reduce.matches && (moving.length || now - started < 1000)))
    ) {
      draw(now)
      last = now
    }
    requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)
  new ResizeObserver(() => {
    if (root.clientWidth && root.clientHeight) {
      renderer.setSize(root.clientWidth, root.clientHeight)
      dirty = true
    }
  }).observe(root)
  function reset() {
    angle = ['inside', 'architecture', 'diffusion'].includes(id) ? 0.56 : 0.23
    elev = 0.42
    zoom = 1
    dirty = true
  }
  function hit(e) {
    const r = root.getBoundingClientRect()
    pick.setFromCamera(
      new T.Vector2(
        ((e.clientX - r.left) / r.width) * 2 - 1,
        1 - (2 * (e.clientY - r.top)) / r.height,
      ),
      camera,
    )
    return pick.intersectObjects(targets, false)[0]?.object
  }
  root.onpointerdown = (e) => {
    if (e.target !== renderer.domElement) return
    root.setPointerCapture(e.pointerId)
    drag = [e.clientX, e.clientY, angle, elev]
  }
  root.onpointermove = (e) => {
    if (!drag) {
      renderer.domElement.style.cursor = hit(e) ? 'pointer' : 'grab'
      return
    }
    angle = drag[2] - (e.clientX - drag[0]) * 0.01
    elev = T.MathUtils.clamp(drag[3] + (e.clientY - drag[1]) * 0.007, -0.5, 1.5)
    dirty = true
  }
  root.onpointercancel = () => (drag = null)
  root.onpointerup = (e) => {
    if (drag && Math.hypot(e.clientX - drag[0], e.clientY - drag[1]) < 6) hit(e)?.userData.click()
    drag = null
  }
  return {
    reset,
    scale: (f) => {
      zoom = T.MathUtils.clamp(zoom * f, 0.6, 1.55)
      dirty = true
    },
    show(next, v) {
      const changed = id !== next
      id = next
      step = v
      if (changed) {
        reset()
        focus = 0
        started = performance.now()
      }
      choice =
        {
          parallel: [0, 1, 1],
          offload: [0, 0, 1],
          pages: [0, 0, 1, 2],
          batching: [0, 1, 2],
          diffusion: [0, 1, 4, 5],
          fusion: [0, 1, 1, 1],
          layout: [0, 1, 2],
          speculate: [0, 1, 1, 1],
          placement: [0, 1, 2],
          fork: [0, 1, 1],
        }[id]?.[step] ?? 0
      build()
    },
  }
}
