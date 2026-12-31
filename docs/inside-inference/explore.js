import { walk, pricePlan } from './walkthrough.js'
import { readingViews, modelForPage } from './camera.js'
import './explore.css'
import { universe } from './world.js'
import { program, denoiserGraph } from './program.js'
import source from './examples/denoiser.txt?raw'
const fixture = denoiserGraph(source)
import sd from './examples/28-sd15-guided.yaml?raw'
import ace from './examples/30-ace-music-streaming.yaml?raw'
import code from './examples/generate.yaml?raw'

const files = { sd, ace, code }
const names = { sd: 'Stable Diffusion', ace: 'ACE Music', code: 'Coding agent' }
const places = {
  search: [
    'The search space',
    'The height of each sample is a teaching score. Penalize complexity or change workloads to see the optimum move.',
    'objective',
  ],
  closed: ['Inside Inference', 'Any Model, Anywhere.', 'inside'],
  overview: [
    'Who drives execution?',
    'A graph caller drives a session directly. A packaged application delegates the next call to the workflow runtime. Both paths converge at the same graph contract.',
    'architecture',
  ],
  services: [
    'Across the layers',
    'Requests can enter through a managed host, a direct SDK call or a bare session. Select a rail to inspect its authority.',
    'scope',
  ],
  package: [
    'Open the package',
    'The program names components, binds their graph ports and defines progress. A caller selects an interface. No device address travels in this file.',
    'package',
  ],
  workflow: [
    'Follow the program',
    'Choose a call to inspect its bindings. Lines connect groups of calls through shared values, including loop carries.',
    'diffusion',
  ],
  tensor: [
    'Inside the latent',
    'Each plane is a channel. The same sample changes as the solver advances. Select a sphere, then scrub the timeline.',
    'diffusion',
  ],
  graph: [
    'Graph sessions',
    'Each session owns a source graph and its bindings. Follow one component into its operations. Smaller policy calls are omitted here.',
    'portable',
  ],
  session: [
    'Inside the graph',
    'The session must preserve all externally visible values. Select a node to track its implementation.',
    'cover',
  ],
  placement: [
    'Who prices the crossing?',
    'Providers price eligible regions. The session checks coverage and transfers. Only a caller that sees the program can account for reuse across calls. Change the link cost to test the boundary.',
    'placement',
  ],
  providers: [
    'Provider offers',
    'A provider can decline a region. Its private rewrites never change the source seen by another provider.',
    'probe',
  ],
  provider: [
    'Inside the provider',
    'These are capabilities. A direct kernel can skip several of them. Select a stage to inspect its contract.',
    'ep',
  ],
  device: [
    'The device',
    'The provider binds live buffers and submits work. Storage stays leased until the last dependent operation finishes.',
    'deploy',
  ],
  kernel: [
    'Inside a dispatch',
    'Compute lanes share the selected region’s ordered boundary. The grid is illustrative. It does not measure utilization or describe a specific chip.',
    'kernel',
  ],
  memory: [
    'Logical and physical',
    'Numbers identify logical blocks. Change the physical order and track one identity across a relocation.',
    'pages',
  ],
  cluster: [
    'Beyond one device',
    'The local device becomes rank zero. Three peers add transfer paths. Rank agreement and per-rank grants precede dispatch.',
    'ranks',
  ],
}
const chain = [
  'closed',
  'overview',
  'package',
  'workflow',
  'graph',
  'session',
  'placement',
  'provider',
  'kernel',
  'memory',
  'cluster',
]
const levels = [
  'overview',
  'services',
  'package',
  'workflow',
  'graph',
  'placement',
  'provider',
  'device',
  'memory',
  'cluster',
]
const labels = [
  'System',
  'Services',
  'Package',
  'Workflow',
  'Sessions',
  'Placement',
  'Providers',
  'Devices',
  'Memory',
  'Cluster',
]
const phases = [
  [
    'Claim',
    'Check operator versions, shapes, effects and ordered source boundaries before comparing cost.',
  ],
  [
    'Optimization',
    'Match a private pattern and check every reader. Extra outputs can prevent fusion.',
  ],
  [
    'Lowering',
    'A direct region, a private operator and a compiled partition can honor the same public contract.',
  ],
  ['Kernel', 'Choose an implementation under the active device, shape and layout guards.'],
  [
    'Weight pack',
    'Retain the immutable source. A device-specific pack has its own identity and lifetime.',
  ],
  [
    'Prepared call',
    'Bind the current invocation. A stale address or invalid guard requires a different prepared path.',
  ],
]
const rails = [
  [
    'Resource Manager',
    'Grants share a budget across model workers. A cancellation cannot reclaim memory that a device still reads.',
  ],
  [
    'Scheduler',
    'Choose among ready calls under grants. Changing queue order cannot override a data dependency.',
  ],
  [
    'State',
    'A provider owns storage. The enclosing invocation resolves the successors visible to other readers.',
  ],
  [
    'Observability',
    'Trace source identities through private rewrites and record the reason for a decline.',
  ],
]
const entry = [
  'Direct SDK → Engine → workflow',
  'Client → Model Host → Engine → workflow',
  'Named inputs → session. The caller owns feedback.',
]
const $ = (s) => document.querySelector(s)
const esc = (t) => t.replaceAll('&', '&amp;').replaceAll('<', '&lt;')
const btn = (action, label, active = false) =>
  '<button data-action="' + action + '" class="' + (active ? 'on' : '') + '">' + label + '</button>'
const pair = (name, value) =>
  '<div class="fact"><span>' + name + '</span><strong>' + value + '</strong></div>'
const deviceName = ['CPU', 'GPU', 'ANE']
export function explorer(read, stopBook) {
  const container = $('#explorer')
  const st = {
    place: 'closed',
    selected: 1,
    op: 0,
    phase: 0,
    entry: 0,
    gpu: true,
    slow: false,
    paged: true,
    block: 0,
    sample: 0,
    fused: false,
    playing: false,
    cursor: 0,
    rail: 0,
    source: false,
    limit: 4,
  }
  let timer,
    world,
    stack = [],
    speed = 1,
    reading
  const setModel = (key) => {
    st.model = program(files[key], key, st.limit)
    st.cursor = 0
    st.override = null
    st.selected = 1
    st.op = 0
    st.fused = false
    st.asset = null
  }
  setModel('sd')
  function lesson(index, alt = false) {
    const item = walk[index]
    if (!item) return visit('overview')
    stop()
    stack = []
    st.limit = 4
    const key = item.model ?? 'sd'
    if (st.model.key !== key || st.model.limit !== 4) setModel(key)
    const eventName =
      key === 'sd' ? 'denoiser' : key === 'code' ? 'decoder' : alt ? 'dit_step' : 'window_gate'
    const calls = st.model.events.flatMap((e, i) => (e.name === eventName ? [i] : []))
    Object.assign(st, {
      lesson: index,
      alt,
      place: item.place,
      selected: 1,
      op: item.place === 'session' || item.place === 'provider' ? 5 : 0,
      gpu: true,
      slow: item.place === 'placement' && alt,
      source: false,
      override: null,
      entry: item.place === 'services' ? 1 : alt && item.place === 'overview' ? 2 : 0,
      rail: alt ? 0 : 1,
      phase: alt ? 5 : 1,
      paged: !alt,
      held: alt,
      penalty: false,
      block: 3,
      fused: false,
      cursor: calls[alt && key !== 'ace' ? 1 : 0],
    })
    render()
  }
  function visit(place, push = true) {
    if (!Object.hasOwn(places, place)) return
    if (st.lesson != null && st.model.key !== 'sd') st.op = 0
    st.lesson = null
    if (reading) stopBook()
    reading = null
    if (st.place !== place && push)
      stack.push({
        place: st.place,
        selected: st.selected,
        op: st.op,
        phase: st.phase,
        source: st.source,
        override: st.override,
      })
    st.place = place
    st.source = place === 'package'
    st.asset = null
    if (place === 'closed') stop()
    render()
  }
  function previous() {
    if (st.lesson != null) return lesson(st.lesson - 1)
    if (reading) return
    if (stack.length) {
      Object.assign(st, stack.pop())
      render()
    } else visit('overview', false)
  }
  function next(d) {
    if (st.lesson != null) return lesson(st.lesson + d)
    if (st.place === 'closed') return lesson(0)
    const i = chain.indexOf(st.place)
    if (st.place === 'search') return visit('overview')
    if (i === -1)
      return visit(
        { services: 'package', providers: 'provider', tensor: 'graph', device: 'kernel' }[st.place],
      )
    if (chain[i + d]) visit(chain[i + d])
  }
  function stop() {
    clearInterval(timer)
    st.playing = false
  }
  function play() {
    stop()
    if (st.cursor === st.model.events.length - 1) st.cursor = 0
    st.playing = true
    timer = setInterval(() => {
      st.cursor++
      if (st.cursor >= st.model.events.length - 1) stop()
      render()
    }, 1100 / speed)
  }
  function seek(i) {
    stop()
    st.cursor = Math.max(0, Math.min(i, st.model.events.length - 1))
    render()
  }
  function handle(a) {
    const n = Number(a.at(-1)),
      p = st.place
    if (a === 'trace') return lesson(0)
    if (a === 'compare' || (a === 'run' && st.lesson != null)) {
      const block = st.block
      lesson(st.lesson, !st.alt)
      if (p === 'memory') {
        st.block = block
        render()
      }
      return
    }
    if (a === 'free') return visit(p, false)
    if (
      st.lesson != null &&
      !['prev', 'next', 'in', 'out', 'reset'].includes(a) &&
      !a.startsWith('mem')
    ) {
      visit(p, false)
    }
    if (Object.hasOwn(places, a)) return visit(a)
    if (a.startsWith('component')) {
      if (p !== 'workflow') visit('workflow')
      st.override = null
      st.op = 0
      const i = st.model.events.findIndex((ev, k) => ev.node === n && k >= st.cursor)
      st.selected = n
      st.source = true
      return seek(i < 0 ? st.model.events.findIndex((ev) => ev.node === n) : i)
    }
    if (a.startsWith('event')) {
      const cursor = Number(a.slice(5))
      if (p === 'package') {
        visit('workflow')
        st.source = true
      }
      return seek(cursor)
    }
    if (a.startsWith('session')) {
      st.selected = n
      st.override = null
      st.op = 0
      return visit('session')
    }
    if (a.startsWith('board') || a.startsWith('ep')) {
      if (n === 1 && !st.gpu) return
      st.override = n
      return visit(a.startsWith('board') ? 'kernel' : 'provider')
    }
    if (a.startsWith('op')) st.op = n
    if (a.startsWith('phase')) st.phase = n
    if (a.startsWith('mem')) st.block = n
    if (a.startsWith('sample')) st.sample = Number(a.slice(6))
    if (a.startsWith('route')) {
      st.entry = n
      if (!['services', 'package'].includes(p)) return visit('services')
    }
    if (a.startsWith('rail')) st.rail = n
    if (a.startsWith('pkg')) {
      if (p !== 'package') visit('package')
      st.source = true
      st.asset = n
    }
    if (a.startsWith('peer')) st.rank = n
    if (a === 'read') {
      stop()
      return read(reading?.s.id ?? places[p][2])
    }
    if (a === 'regularize' && p !== 'search') return
    if (a === 'regularize') st.penalty = !st.penalty
    if (a === 'held') st.held = !st.held
    if (a === 'next') return next(1)
    if (a === 'prev') return previous()
    if (a === 'reset') return world.reset()
    if (a === 'in' || a === 'out') return world.zoom(a === 'in' ? 0.79 : 1.26)
    if (a === 'run') {
      if (st.playing) stop()
      else play()
    }
    if (a === 'forward' || a === 'rewind') return seek(st.cursor + (a === 'forward' ? 1 : -1))
    if (a === 'speed') {
      speed = speed === 1 ? 2 : speed === 2 ? 0.5 : 1
      if (st.playing) play()
    }
    if (a === 'gpu') {
      st.gpu = !st.gpu
      st.override = null
      for (const b of stack) b.override = null
    }
    if (a === 'link') {
      st.slow = !st.slow
      st.override = null
    }
    if (a === 'fuse') st.fused = !st.fused
    if (a === 'paging') st.paged = !st.paged
    if (a === 'source') st.source = !st.source
    if (a === 'limit') {
      stop()
      st.limit = st.limit === 4 ? 2 : 4
      setModel(st.model.key)
    }
    if (a === 'follow') {
      st.selected = st.model.events[st.cursor].node
      st.override = null
      st.op = 0
      return visit('session')
    }
    render()
  }
  function render() {
    const p = st.place,
      m = st.model,
      ev = m.events[st.cursor],
      sd = m.key === 'sd',
      closed = p === 'closed'
    container.classList.toggle('sealed', closed)
    container.classList.toggle('guided', !!reading)
    const item = walk[st.lesson]
    container.classList.toggle('tracing', !!item)
    if (!reading)
      history.replaceState(
        null,
        '',
        item ? '#/world/trace/' + st.lesson + '-' + Number(st.alt) : '#/world/' + p + '/' + m.key,
      )
    st.plan = pricePlan(st.limit, st.slow)
    st.expose = !!item && p === 'session' && st.alt
    container.dataset.place = p
    st.map = st.gpu ? [st.plan.encoder, 1, 1] : [2, 0, 0]
    st.map.push(st.gpu ? 1 : 0, st.gpu ? 1 : 0, 0)
    const label = m.labels[st.selected],
      ep = st.override ?? st.map[st.selected]
    st.device = ep
    st.fixture = sd && st.selected === 1 && reading?.s.id !== 'fusion'
    st.opNames =
      reading?.s.id === 'fusion'
        ? ['X', 'MatMul', 'Add', 'Gelu', 'Y']
        : st.fixture
          ? fixture.nodes.map((n) => n.op)
          : m.key === 'code' && st.selected === 1
            ? ['Project', 'KV append', 'Attention', 'Add', 'Project']
            : ['Input', 'Read', 'Compute', 'Combine', 'Output']
    const [title, story] = places[p]
    const nodeName = m.labels[ev.node]
    $('#modelPick').value = m.key
    $('#worldPath').innerHTML =
      btn('overview', 'NXRT') +
      ' / ' +
      btn('workflow', names[m.key]) +
      ([
        'graph',
        'session',
        'placement',
        'providers',
        'provider',
        'kernel',
        'memory',
        'device',
      ].includes(p)
        ? ' / ' + btn('session', label)
        : '') +
      (['provider', 'kernel', 'memory'].includes(p)
        ? ' / ' + btn('provider', deviceName[ep] + ' EP')
        : '')
    $('#worldRail').innerHTML = levels.map((name, i) => btn(name, labels[i], p === name)).join('')
    let extra = '',
      buttons = '',
      detail = ''
    if (p === 'overview')
      buttons =
        btn('trace', 'Trace a decision →') +
        btn('services', 'See service rails') +
        btn('package', 'Load model')
    if (p === 'services') {
      extra =
        pair('Entry', entry[st.entry]) +
        '<p><b>' +
        rails[st.rail][0] +
        '</b> · ' +
        rails[st.rail][1] +
        '</p>'
      buttons = entry
        .map((_, i) => btn('route' + i, ['SDK', 'Hosted', 'Bare'][i], st.entry === i))
        .join('')
    }
    if (p === 'package') {
      extra =
        pair('Components', m.names.length) + pair('Program', m.key === 'code' ? 'generate' : 'main')
      buttons = btn('workflow', 'Open workflow →') + btn('limit', 'Steps · ' + st.limit)
    }
    if (p === 'workflow') {
      extra =
        pair('Active', nodeName) +
        pair('Outputs', ev.outputs.join(', ') || 'finalize') +
        pair('Loop', ev.iteration || 'Setup') +
        pair('Publication', ev.committed ? 'Committed' : 'Private candidate')
      buttons =
        btn('source', 'YAML', st.source) +
        btn('limit', 'Steps · ' + st.limit) +
        btn('follow', 'Open session') +
        (sd ? btn('tensor', 'Latent') : btn('memory', 'State'))
    }
    if (p === 'tensor') {
      const values = m.frames[ev.progress]
      extra =
        pair('Shape', '[1, 4, 4, 4]') +
        pair('Solver updates', ev.progress) +
        pair('Sample ' + st.sample, values[st.sample].toFixed(6))
      extra +=
        '<div class="preview">' +
        Array.from(
          { length: 16 },
          (_, i) =>
            '<i style="background:rgb(' +
            [0, 16, 32]
              .map((j) => Math.round((Math.tanh(0.4 * values[i + j]) + 1) * 127.5))
              .join(',') +
            ')"></i>',
        ).join('') +
        '</div><small>4 × 4 fixture preview</small>'
      buttons = m.events
        .map((e, k) =>
          e.name === 'solver_step'
            ? btn('event' + k, 'L' + e.progress, e.progress === ev.progress)
            : '',
        )
        .join('')
    }
    if (p === 'graph')
      buttons = m.labels
        .slice(0, 3)
        .map((text, i) => (text ? btn('session' + i, text) : ''))
        .join('')
    if (p === 'session') {
      const operation = fixture.nodes[st.op]
      extra =
        pair('Component', label) +
        pair('Selected', st.opNames[st.op]) +
        (st.fixture
          ? pair('Inputs', operation.inputs.join(' · ')) + pair('Output', operation.output)
          : '') +
        pair('Implementation', st.fused ? 'Grouped region' : 'Separate bindings') +
        '<p>' +
        (st.fixture ? 'SD 1.5 fixture · edges parsed from ONNX. ' : 'Illustrative region. ') +
        'Grouping requires legal boundaries and preserved rounding.</p>'
      buttons = btn('fuse', st.fused ? 'Separate' : 'Group region') + btn('placement', 'Place →')
    }
    if (['placement', 'providers', 'device', 'kernel'].includes(p)) {
      extra = m.labels
        .slice(0, 3)
        .map((v, i) => (v ? pair(v, deviceName[st.map[i]]) : ''))
        .join('')
      if (p === 'placement' && sd)
        extra += pair(
          'Teaching cost',
          st.gpu
            ? 'Local ' + st.plan.local + ' · split ' + st.plan.mixed
            : 'CPU fallback · unpriced',
        )
      if (p === 'kernel')
        extra =
          pair('Operator', st.opNames[st.op]) +
          pair('Target', deviceName[ep]) +
          pair('Binding', ['Host routine', 'Command queue', 'Static program'][ep])
      buttons =
        btn('gpu', st.gpu ? 'Disable GPU' : 'Enable GPU') +
        (p === 'placement'
          ? btn('link', st.slow ? 'Fast link' : 'Slow link') + btn('providers', 'Compare EPs')
          : btn(
              p === 'kernel' ? 'memory' : 'provider',
              p === 'kernel' ? 'Inspect memory' : 'Open EP',
            ))
    }
    if (p === 'provider') {
      const phase = phases[st.phase]
      extra =
        pair('Component', label) +
        pair('Source node', st.opNames[st.op]) +
        pair('Candidate', deviceName[ep] + ' EP') +
        '<p><b>' +
        phase[0] +
        '</b> · ' +
        phase[1] +
        '</p>'
      buttons = btn('providers', 'All providers') + btn('kernel', 'Inspect dispatch →')
    }
    if (p === 'memory') {
      extra =
        pair('Source', label + ' · ' + st.opNames[st.op]) +
        pair('Block', st.block) +
        pair('Slot', st.paged ? [2, 7, 0, 5, 6, 1, 4, 3][st.block] : st.block) +
        pair('Layout', st.paged ? 'Paged' : 'Contiguous') +
        '<p>' +
        (m.key === 'code'
          ? 'The opaque history can survive the current call.'
          : 'This is an illustrative buffer mapping. The latent remains an ordinary tensor.') +
        '</p>'
      buttons =
        btn('paging', st.paged ? 'Use contiguous' : 'Use pages') + btn('cluster', 'Zoom out')
    }
    if (p === 'cluster') {
      extra = pair('Ranks', '4 · simulated') + pair('Inspecting', 'Rank ' + (st.rank ?? 0))
      buttons = btn('device', 'One device') + btn('overview', 'Back to system')
    }
    if (p === 'search')
      $('#worldPath').textContent = 'Prologue　 /　 Software engineering as optimization'
    if (st.source) {
      const line =
        p === 'package'
          ? [
              m.raw.split('\n').findIndex((l) => l === 'components:') + 1,
              ev.line,
              m.raw.split('\n').findIndex((l) => l === 'interfaces:') + 1,
            ][st.asset ?? 1]
          : ev.line
      const first = Math.max(1, line - 2)
      detail =
        '<div class="yaml"><small>V3 · ' +
        m.key +
        ' · L' +
        line +
        '</small>' +
        m.raw
          .split('\n')
          .slice(first - 1, first + 4)
          .map((l, k) => {
            const at = m.events.findIndex((e) => e.line === first + k)
            return at < 0
              ? '<code>' + esc(l) + '</code>'
              : btn('event' + at, esc(l), first + k === line)
          })
          .join('') +
        '</div>'
    }
    if (p === 'search') {
      buttons = btn('regularize', 'Regularize', st.penalty) + btn('held', 'Held out', st.held)
      extra =
        pair('Workload', st.held ? 'Unfamiliar' : 'Visible') +
        pair('Penalty', st.penalty ? '0.6 × complexity' : 'None')
    }
    if (p === 'workflow' && m.key === 'code')
      extra += pair('Candidate KV', ev.progress + ' / ' + st.limit + ' updates')
    const order = levels.indexOf(p)
    $('#inspector').innerHTML =
      '<small>' +
      (order < 0 ? 'Detail' : String(order + 1).padStart(2, '0')) +
      '　/　Simulation</small><h2>' +
      title +
      '</h2><p>' +
      story +
      '</p>' +
      extra +
      '<div class="opts">' +
      buttons +
      '</div>' +
      detail +
      '<button data-action="read" class="readMore">Read chapter ↗</button>'
    if (reading) {
      const { s, i, index, count } = reading
      $('#tourLine').innerHTML =
        '<button data-action="prev">←</button><button id="tourPlay" aria-label="Autoplay reading">▶</button><button data-action="next">→</button><span>' +
        String(index + 1).padStart(2, '0') +
        ' / ' +
        count +
        '　 ·　 ' +
        s.title +
        '</span><div class="grow"></div><button data-action="' +
        p +
        '">Explore layer ↗</button>'
      $('#inspector').innerHTML =
        '<small>Chapter ' +
        s.chapter +
        ' / ' +
        s.status +
        '</small><h2>' +
        s.title +
        '</h2><p>' +
        s.lead +
        '</p><div class="opts">' +
        s.trace
          .map(
            ([name], k) =>
              '<button data-choice="' +
              k +
              '" class="' +
              (k === i ? 'on' : '') +
              '">' +
              name +
              '</button>',
          )
          .join('') +
        '</div><p>' +
        s.trace[i][1] +
        '</p><div class="opts">' +
        (p === 'search' ? buttons : '') +
        '<button id="notesWorld">Notes ↗</button>' +
        btn('read', 'Read page') +
        '</div>'
    }
    $('#time').max = m.events.length - 1
    $('#time').value = st.cursor
    $('#transport').innerHTML =
      btn('rewind', '‹') +
      btn('run', st.playing ? 'Ⅱ' : '▶') +
      btn('forward', '›') +
      btn('speed', speed + '×')
    $('#event').textContent = st.cursor + 1 + ' / ' + m.events.length + '　' + ev.name
    $('#life').textContent = ev.committed
      ? 'Published · turn complete'
      : ev.live.length +
        (ev.live.length === 1 ? ' tracked value · ' : ' tracked values · ') +
        (m.key === 'ace' ? 'simulated window every 4 steps' : 'pending commit')
    $('#worldCanvas').dataset.event = ev.name
    $('#worldCanvas').dataset.model = m.key
    $('#worldCanvas').dataset.selected = label
    $('#worldCanvas').dataset.device = deviceName[ep]
    if (item) {
      const k = st.lesson
      const facts = {
        overview: pair('Driver', st.alt ? 'Caller' : 'Workflow runtime'),
        package: pair('denoiser → noise_pred', st.alt ? 'Invalid binding' : 'Signature matches'),
        workflow:
          pair('Call · YAML L' + ev.line, ev.name) +
          pair('Writes', ev.outputs.join(', ')) +
          (sd ? pair('Reads', ev.inputs.at(-1)) : ''),
        graph: pair('Binding', st.alt ? 'Host staging' : 'DeviceIoBinding'),
        session:
          pair('Region outputs', st.expose ? 'partial + noise_pred' : 'noise_pred') +
          pair('Single-output offer', st.expose ? 'Decline' : 'Eligible if exact'),
        provider: pair('EP boundary', phases[st.phase][0]),
        placement:
          pair('Local', '3 + 8×2 + 3 = ' + st.plan.local) +
          pair('Split', '1 + 8×2 + 3 + ' + st.plan.transfer + ' = ' + st.plan.mixed),
        services: pair('Next grant', st.alt ? 'Audio' : 'Denoiser'),
        memory: pair(
          'Logical → physical',
          st.block + ' → ' + (st.paged ? [2, 7, 0, 5, 6, 1, 4, 3][st.block] : st.block),
        ),
        search: pair('Evaluation', st.alt ? 'Held out' : 'Visible'),
      }
      $('#worldPath').innerHTML =
        btn('free', 'Explore freely') + '　 /　Architecture lab · simulation'
      $('#transport').textContent = k + 1 + ' / ' + walk.length
      $('#event').textContent =
        k === walk.length - 1 ? 'Return to system' : 'Next · ' + walk[k + 1].title
      $('#life').textContent = '← / →'
      $('#inspector').innerHTML =
        '<small>' +
        item.owner +
        '</small><h2>' +
        item.title +
        '</h2><p>' +
        item.text +
        '</p>' +
        facts[p] +
        '<div class="opts">' +
        btn('compare', st.alt ? item.undo : item.test, true) +
        '</div><p>' +
        item.results[Number(st.alt)] +
        '</p><a target="_blank" rel="noopener" href="https://github.com/justinchuby/nxrt/blob/main/' +
        item.source +
        '">' +
        item.source +
        ' ↗</a>'
      $('#inspector').scrollTop = 0
    }
    if (world) world.update(st)
  }
  container.onclick = (e) => {
    const a = e.target.closest('[data-action]')?.dataset.action
    if (a && !(reading && ['next', 'prev'].includes(a))) handle(a)
  }
  $('#time').oninput = (e) => seek(+e.target.value)
  $('#modelPick').onchange = (e) => {
    stop()
    st.limit = 4
    setModel(e.target.value)
    stack = []
    st.override = null
    visit('workflow', false)
  }
  return {
    chapter(s, i, index, count) {
      stop()
      stack = []
      if (!world) this.show()
      document.body.classList.add('exploring')
      if (modelForPage[s.id] && (modelForPage[s.id] !== st.model.key || st.limit !== 4)) {
        st.limit = 4
        setModel(modelForPage[s.id])
        st.override = null
      }
      st.lesson = null
      st.place = readingViews[s.id]
      if (s.id === 'cover') {
        st.selected = 1
        st.op = 5
      }
      if (s.id === 'diffusion') st.cursor = [3, 9, 12, st.model.events.length - 1][i] ?? 0
      if (s.id === 'generate') st.cursor = i
      if (s.id === 'placement') {
        st.slow = i !== 1
        st.gpu = true
        st.override = null
      }
      if (s.id === 'ep') st.phase = i
      if (s.id === 'fusion') {
        st.selected = 1
        st.op = 0
        st.fused = i > 0
        st.place = ['session', 'session', 'provider', 'kernel'][i]
      }
      if (s.id === 'pages') st.paged = i !== 3
      if (s.id === 'scope') st.entry = [2, 0, 1][i]
      if (s.id === 'overfit') st.held = i !== 0
      reading = { s, i, index, count }
      render()
    },
    reading() {
      return !!reading
    },
    show(place = 'closed', key) {
      stack = []
      if (place === 'closed') {
        stop()
        st.limit = 4
        setModel('sd')
        st.override = null
        st.gpu = true
        st.slow = false
        st.entry = 0
      }
      const deepLink = place === 'trace'
      if (!Object.hasOwn(places, place)) place = 'closed'
      if (Object.hasOwn(files, key) && st.model.key !== key) setModel(key)
      if (place === 'tensor' && st.model.key !== 'sd') setModel('sd')
      document.body.classList.add('exploring')
      if (!world) {
        try {
          world = universe($('#worldCanvas'), handle)
        } catch (error) {
          console.warn('WebGL 2 initialization failed. Continuing with the text edition.', error)
          world = { update() {}, zoom() {}, reset() {} }
          $('#worldCanvas').innerHTML =
            '<p>WebGL 2 unavailable. Enable hardware acceleration to explore in 3D.</p>' +
            btn('read', 'Open text edition')
        }
      }

      if (deepLink && /^\d+-[01]$/.test(key))
        return lesson(Number(key.split('-')[0]), key.endsWith('-1'))
      visit(place, false)
    },
    hide() {
      reading = null
      stop()
      document.body.classList.remove('exploring')
    },
    key(k) {
      if (k === 'escape' && st.place === 'closed') {
        $('#index').click()
        return true
      }
      if (k === 'arrowleft' || k === 'pageup') previous()
      else if (k === 'arrowright' || k === 'pagedown' || k === ' ') next(1)
      else if (k === 'p') handle('run')
      else if (k === 'r') world.reset()
      else if (k === 'escape') $('#index').click()
      else return false
      return true
    },
    resume() {
      this.show(st.place)
    },
  }
}
