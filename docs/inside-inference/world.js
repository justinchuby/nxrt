import { denoiserGraph } from './program.js'
import source from './examples/denoiser.txt?raw'
const fixture = denoiserGraph(source)
import * as T from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'

const vec = (...x) => new T.Vector3(...x)
const C = {
  steel: 0x788687,
  porcelain: 0xeae8de,
  teal: 0x226962,
  blue: 0x46768b,
  brass: 0xb28244,
  tin: 0xbac4c2,
  ink: 0x203439,
  violet: 0x847594,
  glass: 0x8fb9bf,
}
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
const lerp = T.MathUtils.lerp
const stations = ['package', 'workflow', 'graph', 'provider', 'device']
const levels = [3.4, 1.7, 0, -1.7, -3.4]
const position = [
  [-2, 0, -1],
  [0, 0, -1],
  [2, 0, -1],
  [-1, 0, 1],
  [1, 0, 1],
  [-2.45, 0, 0.74],
]
export function universe(root, onSelect) {
  const renderer = new T.WebGLRenderer({ alpha: true, antialias: true })
  renderer.setPixelRatio(Math.min(2, devicePixelRatio))
  root.append(renderer.domElement)
  const scene = new T.Scene(),
    camera = new T.OrthographicCamera(-6, 6, 6, -6, 0.05, 100)
  const key = new T.DirectionalLight(0xfff4e0, 2.55),
    rim = new T.DirectionalLight(0xc7eaff, 1.9)
  key.position.set(-5, 9, 5)
  rim.position.set(6, 3, -4)
  scene.add(key, rim, new T.HemisphereLight(0xfffffa, 0xe7ded2, 1.7))
  const objects = new Map(),
    params = [],
    anchors = [],
    pipes = [],
    animated = [],
    geos = new Map(),
    pickables = []
  let current,
    frame,
    press,
    dirty = true,
    last = 0,
    view,
    from,
    start = 0
  const ray = new T.Raycaster()
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  root.append(svg)
  function cache(k, fn) {
    if (!geos.has(k)) geos.set(k, fn())
    return geos.get(k)
  }
  function node(name, parent, pos) {
    const g = new T.Group()
    parent.add(g)
    g.position.set(...pos)
    g.name = name
    objects.set(name, g)
    return g
  }
  function material(color, opacity = 1) {
    const m = new T.MeshStandardMaterial({
      color,
      metalness: 0.28,
      roughness: 0.36,
      opacity,
      transparent: opacity < 1,
      depthWrite: opacity === 1,
    })
    m.userData = { color, opacity }
    return m
  }
  function add(g, geo, p, color, opacity = 1) {
    const o = new T.Mesh(geo, material(color, opacity))
    o.position.set(...p)
    g.add(o)
    return o
  }
  function box(g, p, d, color, opacity = 1, r = 0.055) {
    const geo = cache(
      'b' + d + ':' + r,
      () => new RoundedBoxGeometry(...d, 2, Math.min(r, ...d.map((n) => n * 0.38))),
    )
    const o = add(g, geo, p, color, opacity)
    if (opacity < 1) {
      const edge = cache('e' + d, () => new T.EdgesGeometry(new T.BoxGeometry(...d)))
      const m = new T.LineBasicMaterial({ color, transparent: true, opacity: 0.58 })
      m.userData.opacity = 0.58
      o.add(new T.LineSegments(edge, m))
    }
    return o
  }
  function disk(g, p, r, h, c, a = 1) {
    return add(
      g,
      cache('d' + [r, h], () => new T.CylinderGeometry(r, r, h, 48)),
      p,
      c,
      a,
    )
  }
  function repeat(g, size, points, color) {
    const m = new T.InstancedMesh(
      cache('i' + size, () => new T.BoxGeometry(...size)),
      material(color),
      points.length,
    )
    points.forEach((p, i) => m.setMatrixAt(i, new T.Matrix4().makeTranslation(...p)))
    g.add(m)
    return m
  }
  function target(g, action) {
    g.traverse((o) => {
      if (o.isMesh && !o.userData.action) {
        o.userData.action = action
        pickables.push(o)
      }
    })
  }
  function mark(g, xyz, name, click, show, align = 1) {
    const b = document.createElement('button')
    b.className = 'callout'
    b.onclick = () => onSelect(click)
    b.textContent = name
    root.append(b)
    const line = document.createElementNS(svg.namespaceURI, 'path')
    svg.append(line)
    anchors.push({ g, xyz: vec(...xyz), b, line, show, align, click })
    return b
  }
  function cable(g, pts, c, r = 0.018, flow = () => false) {
    const curve = new T.CatmullRomCurve3(pts.map((p) => vec(...p)))
    const pipe = add(g, new T.TubeGeometry(curve, 36, r, 7, false), [0, 0, 0], c)
    const dot = add(
      g,
      cache('sphere', () => new T.SphereGeometry(0.065, 14, 10)),
      [0, 0, 0],
      C.teal,
    )
    pipes.push({ pipe, dot, curve, flow })
    return pipe
  }
  function pack(g, x, y, z, count, w, c) {
    repeat(
      g,
      [w, 0.034, w * 0.8],
      Array.from({ length: count }, (_, i) => [x, y + i * 0.055, z]),
      C.steel,
    )
    box(g, [x, y + count * 0.055, z], [w, 0.044, w * 0.8], c)
  }
  function die(g, x, y, z, n, size, c) {
    box(g, [x, y, z], [size, 0.13, size], C.ink)
    box(g, [x, y + 0.081, z], [size * 0.95, 0.045, size * 0.95], C.tin)
    const unit = (size * 0.85) / n
    const points = Array.from({ length: n * n }, (_, i) => [
      x + unit * ((i % n) - (n - 1) / 2),
      y + 0.126,
      z + unit * (Math.floor(i / n) - (n - 1) / 2),
    ])
    repeat(g, [unit * 0.91, 0.064, unit * 0.91], points, c)
    repeat(
      g,
      [unit * 0.76, 0.008, unit * 0.07],
      points.map(([a, b, d]) => [a, b + 0.033, d]),
      C.tin,
    )
    box(g, [x, y + 0.17, z], [size * 0.9, 0.026, size * 0.9], C.blue, 0.13)
  }
  function deck(g, w, h, base = false) {
    box(g, [0, -0.075, 0], [w, 0.15, h], base ? C.ink : C.glass, base ? 1 : 0.19)
    if (base) box(g, [0, 0.01, 0], [w - 0.12, 0.075, h - 0.12], C.steel)
    for (const q of [-1, 1]) {
      box(g, [0, -0.075, q * (h / 2 - 0.025)], [w - 0.1, 0.066, 0.034], base ? C.brass : C.tin)
      for (const z of [-1, 1]) {
        const p = [q * (w / 2 - 0.2), 0.028, z * (h / 2 - 0.2)]
        disk(g, p, 0.091, 0.066, C.steel)
        disk(g, [p[0], 0.069, p[2]], 0.046, 0.018, C.brass)
      }
      repeat(
        g,
        [0.027, 0.014, 0.12],
        Array.from({ length: 54 }, (_, i) => [(i - 26.5) * 0.095, 0.057, q * (h / 2 - 0.21)]),
        base ? C.brass : C.steel,
      )
    }
  }
  const machine = node('machine', scene, [0, 0, 0])
  const landscape = node('landscape', scene, [0, 0, -8])
  const field = new T.PlaneGeometry(7.4, 5.6, 48, 36)
  field.rotateX(-Math.PI / 2)
  const surface = add(landscape, field, [0, 0, 0], C.teal, 0.73)
  const latticeSkin = new T.Mesh(
    field,
    new T.MeshBasicMaterial({ wireframe: true, transparent: true, opacity: 0.27, color: 0xf7f1db }),
  )
  latticeSkin.material.userData.opacity = 0.27
  landscape.add(latticeSkin)
  const best = add(landscape, new T.SphereGeometry(0.14, 20, 14), [0, 0, 0], C.brass)
  const optimum = node('optimum', landscape, [0, 0, 0])
  mark(optimum, [0, 0.17, 0], 'Best eligible', 'regularize', ['search'], 1)
  mark(landscape, [3.7, -0.5, 2.8], 'Complexity', 'regularize', ['search'], 1)
  mark(landscape, [-3.7, -0.5, -2.8], 'Workload fit', 'held', ['search'], -1)
  function score(s) {
    const points = field.attributes.position
    let peak = -Infinity
    for (let i = 0; i < points.count; i++) {
      const x = points.getX(i),
        z = points.getZ(i)
      const shared = 1.95 * Math.exp(-0.42 * ((x + 1.7) ** 2 + (z - 0.9) ** 2))
      const tuned = (s.held ? 0.45 : 3.2) * Math.exp(-0.82 * ((x - 1.9) ** 2 + (z + 0.9) ** 2))
      const h =
        shared +
        tuned +
        0.18 * Math.sin(2 * x) * Math.cos(2 * z) -
        0.91 -
        (s.penalty ? 0.6 : 0) * (x + 3.7) * 0.64
      points.setY(i, h)
      if (h > peak) {
        peak = h
        best.position.set(x, h + 0.15, z)
      }
    }
    optimum.position.copy(best.position)
    points.needsUpdate = true
    field.computeVertexNormals()
  }
  const tiers = stations.map((name, i) => {
    const g = node(name, machine, [0, levels[i], 0])
    deck(node('deck' + i, g, [0, 0, 0]), 6.6, 4.45, i === 4)
    mark(
      g,
      [i % 2 ? -3.1 : 3.1, 0, i % 2 ? 1.82 : -1.82],
      ['Model package', 'Workflow runtime', 'Graph sessions', 'Execution providers', 'Hardware'][i],
      name,
      ['overview'],
      i % 2 ? -1 : 1,
    )
    return g
  })
  const [pkg, wf, graph, ep, device] = tiers
  const casing = node('shell', machine, [0, 0, 0])
  box(casing, [0, 0.18, 0], [6.81, 7.71, 4.81], C.glass, 0.14, 0.22)
  // Independent rails join the users of a service. They are not invocation edges.
  const rails = node('rails', machine, [0, 0, 0])
  for (const [i, [x, z, c, name]] of [
    [-3, 1.72, C.brass, 'Resources'],
    [3, 1.72, C.violet, 'Scheduling'],
    [-3, -1.72, C.teal, 'State'],
    [3, -1.72, C.blue, 'Tracing'],
  ].entries()) {
    disk(rails, [x, 0, z], 0.037, 6.86, c)
    for (const y of levels) disk(rails, [x, y + 0.055, z], 0.085, 0.11, c)
    mark(rails, [x, 0, z], name, 'rail' + i, ['services'], z > 0 ? 1 : -1)
  }
  const entry = node('entry', pkg, [0, 0, 0])
  const components = []
  for (let j = 0; j < 3; j++) {
    const x = (j - 1) * 1.95
    const g = node('entry' + j, entry, [x, 0, 0])
    if (j === 0) {
      for (let k = 0; k < 3; k++) pack(g, -0.45 + k * 0.45, 0.07, -0.23, 7, 0.39, C.tin)
    } else if (j === 1) {
      for (let k = 0; k < 5; k++)
        box(
          g,
          [k * 0.045 - 0.09, 0.08 + k * 0.08, -0.2],
          [1.33, 0.044, 1.39],
          k === 4 ? C.teal : C.porcelain,
        )
      repeat(
        g,
        [0.71, 0.014, 0.035],
        Array.from({ length: 6 }, (_, i) => [0.11, 0.433, i * 0.14 - 0.61]),
        C.tin,
      )
    } else {
      for (let k = 0; k < 3; k++)
        disk(g, [(k - 1) * 0.41, 0.18, -0.2], 0.18, 0.32, [C.steel, C.blue, C.brass][k])
    }
    mark(
      g,
      [0, 0.5, -0.23],
      ['Weights', 'Inference metadata', 'Assets'][j],
      'pkg' + j,
      ['package'],
      j - 1,
    )
    target(g, 'pkg' + j)
    const session = node('session' + j, graph, [x, 0.02, 0])
    box(session, [0, 0.32, 0], [1.69, 0.64, 2.6], C.blue, 0.16)
    const ops = []
    for (let k = 0; k < 5; k++) {
      const a = [-0.45 + (k % 2) * 0.85, 0.27, -0.89 + k * 0.44]
      disk(session, a, 0.17, 0.18, k === 4 ? C.brass : C.blue)
      if (k) cable(session, [ops[k - 1], a], C.teal)
      ops.push(a)
    }
    target(session, 'session' + j)
    const provider = node('ep' + j, ep, [x, 0.07, 0])
    pack(provider, -0.41, 0.01, 0, 6, 0.56, C.tin)
    die(provider, 0.33, 0.1, 0, j + 2, 0.8, C.teal)
    box(provider, [0, 0.26, 0], [1.66, 0.57, 1.74], C.blue, 0.13)
    target(provider, 'ep' + j)
    const board = node('board' + j, device, [x, 0.11, 0])
    die(board, 0, 0.05, -0.39, [4, 10, 6][j], 1.68, [C.teal, C.blue, C.ink][j])
    for (let a = 0; a < 4; a++) pack(board, (a - 1.5) * 0.42, 0.03, 1.08, 5, 0.36, C.brass)
    repeat(
      board,
      [0.035, 0.02, 0.4],
      Array.from({ length: 25 }, (_, i) => [(i - 12) * 0.065, 0.04, 0.62]),
      C.brass,
    )
    target(board, 'board' + j)
    mark(board, [0, 0.34, -0.42], ['CPU', 'GPU', 'ANE'][j], 'board' + j, ['device'], j - 1)
    mark(
      provider,
      [0, 0.52, 0],
      ['CPU EP', 'GPU EP', 'ANE EP'][j],
      'ep' + j,
      ['providers', 'placement'],
      j - 1,
    )
    const tag = mark(session, [0, 0.68, 0], '', 'session' + j, ['graph', 'placement'], j - 1)
    components.push({ session, tag, provider, board })
  }
  const choices = ['Direct SDK', 'Model Host', 'Bare session']
  const routes = choices.map((name, i) => {
    const x = (i - 1) * 1.91
    const ring = disk(pkg, [x, 0.18, 1.22], 0.28, 0.18, C.teal)
    target(ring, 'route' + i)
    mark(pkg, [x, 0.19, 1.22], name, 'route' + i, ['package', 'services'], i - 1)
    const stop = i === 2 ? 0 : 1.7
    return cable(
      machine,
      [
        [x, 3.56, 1.22],
        [x, 3.1, 2.48],
        [x, stop + 0.57, 2.46],
        [i === 2 ? 0 : x, stop + 0.2, 1.38],
      ],
      C.teal,
      0.03,
      () => current.entry === i,
    )
  })
  const cells = position.map(([x, , z], i) => {
    const group = node('component' + i, wf, [x, 0, z])
    disk(group, [0, 0.095, 0], 0.454, 0.14, C.steel)
    const cap = disk(group, [0, 0.23, 0], 0.39, 0.18, C.teal)
    disk(group, [0, 0.338, 0], 0.32, 0.035, C.porcelain)
    const core = disk(group, [0, 0.373, 0], 0.225, 0.04, C.teal)
    const tag = mark(
      group,
      [0, 0.38, 0],
      '',
      'component' + i,
      ['workflow'],
      i < 3 ? i - 1 : i === 4 ? 1 : -1,
    )
    target(group, 'component' + i)
    return { group, cap, core, tag }
  })
  const links = []
  for (let a = 0; a < 6; a++)
    for (let b = 0; b < 6; b++)
      if (a !== b) {
        const [x, , z] = position[a],
          [u, , v] = position[b]
        const q = cable(
          wf,
          [
            [x, 0.23, z],
            [(x + u) / 2, 0.48 + Math.abs(b - a) * 0.074, (v + z) / 2 + (a < b ? 0.21 : -0.21)],
            [u, 0.23, v],
          ],
          C.violet,
          0.02,
          () => frame.node === b && frame.sources.includes(a),
        )
        links.push({ a, b, q })
      }
  const assignments = []
  for (let a = 0; a < 3; a++)
    for (let b = 0; b < 3; b++) {
      const x = (a - 1) * 1.95,
        u = (b - 1) * 1.95
      const q = cable(
        machine,
        [
          [x, 0.2, 0],
          [x, -0.44, (a - 1) * 0.52],
          [u, -1.07, (a - 1) * 0.45],
          [u, -1.53, 0],
        ],
        C.teal,
        0.043,
        () => frame.node === a,
      )
      assignments.push({ a, b, q })
    }
  for (let i = 0; i < 3; i++) {
    const x = (i - 1) * 1.95
    cable(
      machine,
      [
        [x, 1.94, -1],
        [x, 0.64, -0.65],
        [x, 0.2, 0],
      ],
      C.blue,
      0.024,
      () => frame.node === i,
    )
    cable(
      machine,
      [
        [x, -1.58, 0],
        [x, -2.67, -0.2],
        [x, -3.21, -0.38],
      ],
      C.teal,
      0.028,
      () => current.map[frame.node] === i,
    )
  }
  const detail = node('detail', graph, [0, 0.32, 0])
  const coords = [
    [-2.4, -1],
    [-0.91, -1],
    [-2.4, 1.26],
    [-0.91, 1.26],
    [-0.91, 0.12],
    [0.72, -0.5],
    [2.37, 0.38],
  ]
  const inner = Array.from({ length: 7 }, (_, i) => {
    const [x, z] = coords[i]
    const part = node('op' + i, detail, [x, 0, z])
    disk(part, [0, 0, 0], 0.4, 0.23, C.blue)
    disk(part, [0, 0.135, 0], 0.3, 0.05, C.porcelain)
    repeat(
      part,
      [0.026, 0.08, 0.3],
      Array.from({ length: 6 }, (_, k) => [(k - 2.5) * 0.065, 0.19, 0]),
      C.teal,
    )
    target(part, 'op' + i)
    const tag = mark(part, [0, 0.23, 0], '', 'op' + i, ['session'], i < 2 ? -1 : i > 2 ? 1 : 0)

    return { part, tag }
  })
  const graphWires = [
    fixture.edges,
    [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 4],
    ],
  ].flatMap((edges, kind) =>
    edges.map(([a, b]) => {
      const [x, z] = kind ? [(a - 2) * 1.13, a % 2 ? 0.4 : -0.4] : coords[a]
      const [u, v] = kind ? [(b - 2) * 1.13, b % 2 ? 0.4 : -0.4] : coords[b]
      const obj = cable(
        detail,
        [
          [x, 0, z],
          [u, 0, v],
        ],
        C.teal,
        0.024,
        () => current.op === b,
      )
      return { kind, obj }
    }),
  )
  const handoff = node('handoff', graph, [0, 0, 0])
  const borrowed = cable(
    handoff,
    [
      [-1.95, 0.7, 0],
      [-1, 1.02, 0.23],
      [0, 0.7, 0],
    ],
    C.teal,
    0.048,
    () => true,
  )
  const staged = cable(
    handoff,
    [
      [-1.95, 0.7, 0],
      [-1.95, 1.1, 1.62],
      [-0.9, 1.15, 1.62],
      [0, 0.7, 0],
    ],
    C.brass,
    0.048,
    () => true,
  )
  const hostCopy = node('hostCopy', handoff, [-1, 1.12, 1.62])
  pack(hostCopy, 0, 0, 0, 5, 0.6, C.brass)
  const valueTag = mark(handoff, [-1, 1.4, 1.68], '', 'session1', ['graph'], 0)
  // Lift a source value out of the candidate. Its extra use changes the
  // required output set without changing the original six data edges.
  const extraUse = node('observable', detail, [0, 0, 0])
  cable(
    extraUse,
    [
      [0.72, 0.18, -0.5],
      [0.72, 0.95, -0.5],
      [1.65, 1.04, -1.36],
    ],
    C.brass,
    0.042,
    () => true,
  )
  disk(extraUse, [1.65, 1.04, -1.36], 0.17, 0.14, C.brass)
  const useTag = mark(extraUse, [1.65, 1.04, -1.36], '', 'op5', ['session'], 1)
  const region = node('candidate', detail, [1.55, 0.02, -0.06])
  box(region, [0, 0, 0], [2.84, 0.6, 2.06], C.teal, 0.16, 0.2)
  const returnPath = node('returnPath', machine, [0, 0, 0])
  cable(
    returnPath,
    [
      [0, -1.42, 0],
      [0.4, -0.36, 2.6],
      [0.7, 1, 2.62],
      [0, 2.05, -1],
    ],
    C.brass,
    0.04,
    () => true,
  )
  const returnTag = mark(returnPath, [0.64, 0.92, 2.6], '', 'workflow', ['overview'], 1)
  const transfer = node('conditioning', machine, [0, 0, 0])
  cable(
    transfer,
    [
      [1.95, -1.32, 0],
      [1.82, -0.96, 1.78],
      [0.2, -0.96, 1.78],
      [0, -1.32, 0],
    ],
    C.brass,
    0.05,
    () => true,
  )
  const transferTag = mark(transfer, [1, -0.96, 1.78], '', 'link', ['placement'], 0)
  const signature = node('signature', pkg, [0, 0, 0])
  cable(
    signature,
    [
      [0, 0.5, 0],
      [0, 1, -0.6],
      [1.95, 0.36, 0],
    ],
    C.brass,
    0.043,
    () => true,
  )
  const signatureTag = mark(signature, [0, 1, -0.6], '', 'pkg1', ['package'], 0)
  const grant = node('grant', rails, [0, 0, 0])
  const grantTag = mark(grant, [-3, 1.66, 1.72], '', 'rail0', ['services'], -1)
  const grants = [0, 1].map((i) =>
    cable(
      grant,
      [
        [-3, 1.7, 1.72],
        [-2.75, 0.5, 2.22],
        [i ? -1.95 : 0, 0.38, 0],
      ],
      C.brass,
      0.055,
      () => true,
    ),
  )
  const conditioning = [0, 1].map((i) =>
    cable(
      wf,
      [
        [-2, 0.42, -1],
        [-1, 0.85, i ? -0.25 : -1.7],
        [0, 0.42, -1],
      ],
      C.brass,
      0.047,
      () => true,
    ),
  )
  const cutaway = node('cutaway', ep, [0, 0.32, 0])
  const phases = ['Claim', 'Optimization', 'Lowering', 'Kernel', 'Weight pack', 'Prepared call']
  const stages = phases.map((name, i) => {
    const g = node('phase' + i, cutaway, [0, (2.5 - i) * 0.79, 0])
    box(g, [0, 0, 0], [3, 0.085, 1.85], C.glass, 0.32)
    if (i === 4) for (let j = 0; j < 5; j++) pack(g, (j - 2) * 0.52, 0.05, 0, 4, 0.45, C.steel)
    else if (i === 3) die(g, 0, 0.12, 0, 7, 1.22, C.teal)
    else
      for (let j = 0; j < 4; j++) {
        disk(g, [(j - 1.5) * 0.62, 0.14, 0], 0.2, 0.17, i === 2 ? C.brass : C.blue)
        if (j) box(g, [(j - 2) * 0.62, 0.16, 0], [0.38, 0.047, 0.05], C.ink)
      }
    mark(g, [i % 2 ? -1.36 : 1.36, 0, 0], name, 'phase' + i, ['provider'], i % 2 ? -1 : 1)
    target(g, 'phase' + i)
    return g
  })
  const bank = node('bank', device, [0, 0.68, 1.1])
  const history = node('history', wf, [-1.7, 0.18, 0.32])
  const slots = Array.from({ length: 4 }, (_, i) => {
    const g = node('token' + i, history, [(i - 1.5) * 0.43, 0, 0])
    pack(g, 0, 0.04, 0, 5, 0.37, C.brass)
    target(g, 'memory')
    return g
  })
  mark(history, [0, 0.38, 0.15], 'history · KV', 'memory', ['workflow'], -1)
  const historyLink = cable(
    history,
    [
      [0.55, 0.15, 0],
      [1.53, 0.45, -0.43],
      [1.7, 0.08, -1.32],
    ],
    C.brass,
    0.026,
    () => frame.node === 1,
  )
  const blocks = Array.from({ length: 8 }, (_, i) => {
    const g = node('mem' + i, bank, [0, 0, 0])
    const cap = box(g, [0, 0.04, 0], [0.45, 0.08, 0.86], C.brass)
    repeat(
      g,
      [0.025, 0.015, 0.68],
      Array.from({ length: 9 }, (_, j) => [(j - 4) * 0.044, 0.09, 0]),
      C.porcelain,
    )
    target(g, 'mem' + i)
    return { g, cap, tag: mark(g, [0, 0.1, 0], String(i), 'mem' + i, ['memory'], 0) }
  })
  const lattice = node('values', wf, [0, 0.3, 0.1])
  const samples = Array.from({ length: 64 }, (_, i) => {
    const o = add(
      lattice,
      cache('voxel', () => new T.SphereGeometry(0.16, 16, 12)),
      [
        ((i % 4) - 1.5) * 0.58,
        (1.5 - Math.floor(i / 16)) * 0.81,
        ((Math.floor(i / 4) % 4) - 1.5) * 0.58,
      ],
      C.blue,
    )
    target(o, 'sample' + i)
    return o
  })
  const peers = []
  for (const [i, [x, z]] of [
    [-8, 0],
    [0, -6],
    [-8, -6],
  ].entries()) {
    const g = node('peer' + i, machine, [x, -3.4, z])
    deck(g, 6.6, 4.45, true)
    for (let j = -1; j <= 1; j++) die(g, j * 1.98, 0.14, 0, 7, 1.76, C.blue)
    const link = cable(
      machine,
      [
        [0, -3.2, -0.35],
        [x / 2, -1.2, z / 2],
        [x, -3.2, z],
      ],
      C.brass,
      0.047,
      () => true,
    )
    mark(g, [0, 0.34, 0], 'Rank ' + (i + 1), 'peer' + (i + 1), ['cluster'], 0)
    peers.push({ g, link })
  }
  mark(device, [0, 0.38, 0], 'Rank 0', 'peer0', ['cluster'], 0)
  // Orthographic framing keeps physical distances comparable across cuts.
  function pose(s) {
    const j = s.selected % 3,
      x = ((['provider', 'kernel', 'memory'].includes(s.place) ? s.device : j) - 1) * 1.95
    return {
      search: [0, 0.18, -8, 10.9, 0.53, 0.54],
      closed: [0, 0, 0, 9, 0.61, 0.49],
      overview: [0, 0, 0, 10.6, 0.56, 0.32],
      services: [0, 0, 0, 10.6, 1.31, 0.25],
      package: [0, 3.45, 0, 8.95, 0.35, 0.67],
      workflow: [0, 1.94, 0, 9, 0.18, 0.94],
      tensor: [0, 2.1, 0, 5.1, 0.54, 0.39],
      graph: [0, 0.3, 0, 9.1, 0.42, 0.51],
      session: [x, 0.34, 0, 7.55, 0.115, 0.98],
      placement: [0, -0.56, 0, 8.7, 0.16, 0.46],
      providers: [0, -1.49, 0, 8.3, 0.42, 0.66],
      provider: [x, -1.38, 0, 6.5, 0.52, 0.34],
      device: [0, -3.18, 0, 9.05, 0.41, 0.65],
      kernel: [x, -3.06, -0.3, 3.34, 0.47, 0.81],
      memory: [x, -2.66, 1.1, 5.75, 0.23, 0.72],
      cluster: [-4, -3.1, -3, 20, 0.46, 0.64],
    }[s.place]
  }
  const state = { x: 0, y: 0, z: 0, width: 9, a: 0.61, e: 0.49 }
  const keys = Object.keys(state)
  function travel(s) {
    const goal = pose(s)
    from = { ...state }
    view = Object.fromEntries(keys.map((k, i) => [k, goal[i]]))
    start = performance.now()
  }
  function fade(group, alpha) {
    if (group.userData.fade === alpha && [machine, scene].includes(group.parent)) return
    group.userData.fade = alpha
    group.visible = alpha > 0.016
    group.traverse((o) => {
      if (!o.material) return
      const m = o.material
      m.opacity = alpha * m.userData.opacity
      m.transparent = m.opacity < 0.999
      m.depthWrite = !m.transparent
    })
  }
  function update(s) {
    root.dataset.settled = 'false'
    const change =
      current?.place !== s.place || current?.selected !== s.selected || current?.device !== s.device
    current = { ...s }
    frame = s.model.events[s.cursor]
    if (change) travel(s)
    const { place: p, selected: j, model: m } = s
    const full = ['closed', 'overview', 'services'].includes(p)
    const inPlan = p === 'placement'
    const show = (g, v) => {
      g.userData.goal = v ? 1 : 0
    }
    const guided = s.lesson != null
    const bare = guided && p === 'overview' && s.alt
    show(returnPath, guided && p === 'overview' && !bare)
    returnTag.textContent = guided && !bare ? 'noise_pred ↑' : ''
    show(transfer, inPlan && m.key === 'sd' && s.map[0] === 2 && s.map[1] === 1)
    transferTag.textContent =
      m.key === 'sd' && s.map[0] === 2 && s.map[1] === 1 ? 'conditioning · ×1' : ''
    show(extraUse, s.expose)
    useTag.textContent = s.expose ? 'partial ↗' : ''
    show(region, p === 'session' && s.fixture && !s.expose && (guided || s.fused))
    show(signature, guided && p === 'package')
    signature.children[0].visible = !s.alt
    for (const a of anchors) {
      if (a.g !== signature && a.click.startsWith('pkg'))
        a.b.textContent = (
          guided
            ? ['main', 'invoke denoiser', 'Graph signature']
            : ['Weights', 'Inference metadata', 'Assets']
        )[Number(a.click.at(-1))]
    }
    signatureTag.textContent = guided ? (s.alt ? 'missing output' : 'noise_pred ✓') : ''
    show(grant, guided && p === 'services')
    grantTag.textContent = guided ? (s.alt ? 'Audio lease' : 'Image lease') : ''
    grants.forEach((q, i) => (q.visible = i === Number(s.alt)))
    conditioning.forEach((q, i) => (q.visible = guided && m.key === 'sd' && i === Number(s.alt)))
    show(landscape, p === 'search')
    if (p === 'search') score(s)
    const groups = [
      ['package'],
      ['workflow', 'tensor'],
      ['graph', 'session', 'placement'],
      ['provider', 'providers', 'placement'],
      ['device', 'kernel', 'memory', 'cluster'],
    ]
    tiers.forEach((g, i) => show(g, bare ? i >= 2 : full || groups[i].includes(p)))
    show(casing, p === 'closed')
    show(rails, full && !bare)
    show(handoff, guided && p === 'graph')
    borrowed.visible = !s.alt
    staged.visible = hostCopy.visible = !!s.alt
    valueTag.textContent = guided ? (s.alt ? 'Host copy' : 'Value · borrowed') : ''

    for (let i = 0; i < 5; i++)
      show(
        objects.get('deck' + i),
        !((i === 3 && p === 'provider') || (i === 4 && ['kernel', 'memory'].includes(p))),
      )
    show(detail, p === 'session')
    show(cutaway, p === 'provider')
    show(lattice, p === 'tensor')
    show(bank, p === 'memory')
    for (const { g, link } of peers) {
      show(g, p === 'cluster')
      link.visible = p === 'cluster'
    }
    routes.forEach((o, i) => (o.visible = full && i === s.entry))
    for (const { q, a, b } of links)
      q.visible = m.edges.some(([i, j]) => i === a && j === b) && p !== 'tensor'
    for (const { q, a, b } of assignments)
      q.visible = (inPlan || full) && m.labels[a] && s.map[a] === b
    for (let i = 0; i < 3; i++) {
      const { tag, provider, session, board } = components[i]
      tag.textContent = m.labels[i]
      show(session, p !== 'session' && !!m.labels[i])
      show(provider, p !== 'provider' && (s.gpu || i !== 1))
      show(board, !['memory', 'kernel'].includes(p) || i === s.device)
      board.scale.y = !s.gpu && i === 1 ? 0.1 : 1
    }
    cells.forEach(({ group, tag, core, cap }, i) => {
      tag.textContent =
        guided && m.key === 'sd' && i === 0
          ? s.alt
            ? 'conditional'
            : 'unconditional'
          : m.labels[i]
      show(group, !!m.labels[i] && p !== 'tensor')
      core.material.color.set(frame.node === i ? C.brass : C.teal)
      cap.material.color.set(i === j ? C.ink : C.blue)
    })
    show(history, m.key === 'code')
    slots.forEach((g, i) => show(g, i < frame.progress))
    const ops = s.opNames
    for (const { kind, obj } of graphWires) obj.visible = kind === (s.fixture ? 0 : 1)
    inner.forEach(({ part }, i) => {
      part.visible = i < ops.length
      part.position.set(
        ...(s.fixture ? [coords[i][0], 0, coords[i][1]] : [(i - 2) * 1.13, 0, i % 2 ? 0.4 : -0.4]),
      )
    })
    inner.forEach(({ tag, part }, i) => {
      tag.textContent = guided && s.fixture && i >= 5 ? fixture.nodes[i].output : (ops[i] ?? '')
      part.children[0].material.color.set(s.op === i ? C.brass : C.blue)
    })
    stages.forEach((g, i) => g.children[0].material.color.set(s.phase === i ? C.brass : C.glass))
    samples.forEach((o, i) => {
      const v = m.frames[frame.progress]?.[i] ?? 0
      o.scale.setScalar(0.52 + Math.min(1, Math.abs(v) * 0.45))
      o.material.color.set(i === s.sample ? C.brass : v > 0 ? C.teal : C.violet)
    })
    blocks.forEach(({ g, cap, tag }, i) => {
      const slot = s.paged ? [2, 7, 0, 5, 6, 1, 4, 3][i] : i
      g.userData.dest = [((slot % 4) - 1.5) * 0.6, 0, Math.floor(slot / 4) * 1.06 - 0.53]
      cap.material.color.set(i === s.block ? C.teal : C.brass)
      tag.textContent = String(i)
    })
    params.length = 0
    for (const g of objects.values()) if (g.userData.goal !== undefined) params.push(g)
    for (const a of anchors) {
      const active =
        !(bare && ['workflow', 'package'].includes(a.click)) &&
        !(guided && a.click.startsWith('route')) &&
        !(guided && a.g === rails && a.click.startsWith('rail')) &&
        a.show.includes(p) &&
        a.b.textContent &&
        (a.g !== history || m.key === 'code')
      a.b.hidden = !active
      a.line.style.display = active ? '' : 'none'
      a.b.classList.toggle(
        'lit',
        a.click === 'component' + frame.node ||
          (guided && p === 'services' && a.click === 'rail' + s.rail) ||
          a.click === 'mem' + s.block ||
          a.click === 'op' + s.op ||
          a.click === 'phase' + s.phase ||
          a.click === 'route' + s.entry,
      )
    }
    dirty = true
  }
  function draw(t) {
    const w = root.clientWidth,
      h = root.clientHeight
    if (!w || !h) return
    const dt = Math.min(100, t - last)
    last = t
    const fraction = reduced.matches ? 1 : T.MathUtils.clamp((t - start) / 1050, 0, 1)
    const smooth = fraction * fraction * (3 - 2 * fraction)
    if (view) {
      for (const k of keys) state[k] = lerp(from[k], view[k], smooth)
      if (fraction === 1) view = null
    }
    const ease = reduced.matches ? 1 : 1 - Math.exp(-dt / 190)
    let anim = false
    function mix(a, b) {
      if (Math.abs(a - b) < 0.002) return b
      anim = true
      return lerp(a, b, ease)
    }
    const s = current,
      p = s.place
    const size = state.width,
      scale = Math.min(
        w / size,
        h / (size * (p === 'overview' || p === 'services' || p === 'closed' ? 0.99 : 0.81)),
      )
    camera.left = -(camera.right = w / scale / 2)
    camera.bottom = -(camera.top = h / scale / 2)
    const a = state.a + (p === 'closed' && !reduced.matches ? 0.11 * Math.sin(t * 0.00046) : 0)
    const center = vec(state.x, state.y, state.z)
    camera.position
      .set(
        Math.sin(a) * Math.cos(state.e) * 28,
        Math.sin(state.e) * 28,
        Math.cos(a) * Math.cos(state.e) * 28,
      )
      .add(center)
    camera.lookAt(center)
    camera.updateProjectionMatrix()
    machine.scale.y = mix(machine.scale.y, p === 'closed' ? 0.61 : 1)
    for (const g of params) {
      const alpha = mix(g.userData.fade ?? g.userData.goal, g.userData.goal)
      fade(g, alpha)
    }
    const x =
      ((['provider', 'kernel', 'memory'].includes(s.place) ? s.device : s.selected % 3) - 1) * 1.95
    for (const g of [detail, cutaway, bank]) {
      g.position.x = mix(g.position.x, x)
      g.scale.setScalar(0.19 + 0.81 * g.userData.fade)
    }
    for (const { g } of blocks) {
      const [tx, ty, tz] = g.userData.dest
      g.position.x = mix(g.position.x, tx)
      g.position.z = mix(g.position.z, tz)
    }
    detail.scale.x *= mix(detail.userData.width ?? 1, s.fused ? 0.66 : 1)
    detail.userData.width = detail.scale.x / (0.19 + 0.81 * detail.userData.fade)
    cells.forEach(({ group }, i) => {
      group.position.x = mix(group.position.x, position[i][0])
      group.position.y = mix(group.position.y, i === frame.node ? 0.12 : 0)
    })
    for (const { pipe, curve, dot, flow } of pipes) {
      if (
        pipe.parent === machine &&
        !assignments.some((l) => l.q === pipe) &&
        !routes.includes(pipe) &&
        !peers.some((l) => l.link === pipe)
      ) {
        const y = curve.points[0].y
        const i = Math.round(curve.points[0].x / 1.95) + 1
        pipe.visible =
          ['closed', 'overview', 'services'].includes(p) &&
          !(p === 'overview' && s.lesson != null && s.alt && y > 0) &&
          (y < 0 ? s.gpu || i !== 1 : !!s.model.labels[i])
      }
      dot.visible = pipe.visible && flow()
      if (dot.visible)
        dot.position.copy(
          curve.getPointAt(
            reduced.matches ? 0.52 : s.playing || s.lesson != null ? (t * 0.00055) % 1 : 0.56,
          ),
        )
    }
    renderer.render(scene, camera)
    for (const { g, xyz, b, line, align } of anchors) {
      if (b.hidden) continue
      const v = xyz.clone().applyMatrix4(g.matrixWorld).project(camera)
      const ox = (w * (1 + v.x)) / 2,
        oy = (h * (1 - v.y)) / 2
      const side = ['overview', 'services', 'provider'].includes(p)
      const dx =
        p === 'session' && s.fixture
          ? g.position.z === 0.12
            ? -68
            : g.position.x > 2
              ? 54
              : 0
          : side
            ? align * w * 0.127
            : align * 24
      const dy =
        p === 'session' && s.fixture
          ? g.position.z > 0.8
            ? 44
            : g.position.z < -0.4
              ? -43
              : 0
          : side
            ? -9
            : p === 'workflow' && xyz.y && g.position.z > 0
              ? 36
              : p === 'memory'
                ? -14
                : -36
      const bx = T.MathUtils.clamp(ox + dx, b.offsetWidth / 2 + 3, w - b.offsetWidth / 2 - 3)
      const by = T.MathUtils.clamp(oy + dy, 16, h - 16)
      b.style.transform = 'translate(-50%,-50%) translate(' + bx + 'px,' + by + 'px)'
      line.setAttribute(
        'd',
        'M' + ox + ' ' + oy + ' L' + (ox + dx * 0.4) + ' ' + by + ' L' + bx + ' ' + by,
      )
    }
    dirty = anim || !!view
    root.dataset.settled = String(!dirty)
    root.dataset.camera = state.width.toFixed(4)
  }
  function tick(t) {
    if (
      current &&
      root.offsetWidth &&
      t - last > 24 &&
      (dirty ||
        (!reduced.matches &&
          (current.place === 'closed' || current.playing || current.lesson != null)))
    )
      draw(t)
    requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)
  new ResizeObserver(() => {
    if (root.clientWidth) {
      renderer.setSize(root.clientWidth, root.clientHeight)
      dirty = true
    }
  }).observe(root)
  function hit(e) {
    const r = root.getBoundingClientRect()
    ray.setFromCamera(
      new T.Vector2((2 * (e.clientX - r.x)) / r.width - 1, 1 - (2 * (e.clientY - r.y)) / r.height),
      camera,
    )
    return ray.intersectObjects(pickables, false).find(({ object }) => {
      for (let g = object; g; g = g.parent) if (!g.visible || g.userData.goal === 0) return false
      return true
    })?.object.userData.action
  }
  const el = renderer.domElement
  el.onpointerdown = (e) => {
    el.setPointerCapture(e.pointerId)
    press = [e.clientX, e.clientY, state.a, state.e]
  }
  el.onpointermove = (e) => {
    if (!press) {
      el.style.cursor = hit(e) ? 'pointer' : 'grab'
      return
    }
    view = null
    state.a = press[2] - (e.clientX - press[0]) * 0.009
    state.e = T.MathUtils.clamp(press[3] + (e.clientY - press[1]) * 0.006, -0.8, 1.52)
    dirty = true
  }
  el.onpointercancel = () => (press = null)
  el.onpointerup = (e) => {
    if (press && Math.hypot(press[0] - e.clientX, press[1] - e.clientY) < 5) {
      const action = hit(e)
      if (action) onSelect(action)
    }
    press = null
  }
  function zoom(f) {
    view = null
    state.width = T.MathUtils.clamp(state.width * f, 1.6, 28)
    dirty = true
  }
  el.onwheel = (e) => {
    e.preventDefault()
    if (current.place === 'closed') onSelect('overview')
    else zoom(Math.exp(e.deltaY * 0.001))
  }
  return {
    update,
    zoom,
    reset: () => {
      travel(current)
      dirty = true
    },
  }
}
