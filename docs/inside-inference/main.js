import { explorer } from './explore.js'
import '@fontsource/ibm-plex-mono/latin-500.css'
import './style.css'
import {
  createIcons,
  LayoutGrid,
  Keyboard,
  Maximize,
  ArrowRight,
  ArrowLeft,
  RotateCcw,
  Minus,
  Plus,
  NotebookText,
  X,
  Play,
  Pause,
  Layers,
  ChevronRight,
} from 'lucide'
import { slides as all, chapters, parts, part, readings } from './atlas.js'
import { exhibit, supported } from './machine.js'
const icons = () =>
  createIcons({
    icons: {
      LayoutGrid,
      Keyboard,
      Maximize,
      ArrowRight,
      ArrowLeft,
      RotateCcw,
      Minus,
      Plus,
      NotebookText,
      X,
      Play,
      Pause,
      Layers,
      ChevronRight,
    },
  })
const $ = (s) => document.querySelector(s)
const pad = (n) => String(n).padStart(2, '0')
const roman = ['I', 'II', 'III', 'IV']
const url = 'https://github.com/justinchuby/nxrt/blob/main/'
let index = 0,
  step = 0,
  timer,
  slides = all,
  deck = 0,
  mode
const modal = $('dialog')
const canvas = exhibit($('#stage'))
const tour = explorer(
  (id) => {
    play(false)
    tour.hide()
    open(id)
  },
  () => play(false),
)
function enter(resume = false) {
  play(false)
  if (resume) tour.resume()
  else tour.show()
}
const esc = (text) => text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')
function openPanel(html) {
  play(false)
  $('#panel').innerHTML = html
  modal.showModal()
  modal.scrollTop = 0
}
function sources(s) {
  const extra = {
    pages: [
      'specs/inference/examples/generate.yaml',
      'specs/inference/STATE.md',
      'crates/nxrt-engine/tests/state_kv_pages/invoke/projected/traffic.rs',
    ],
    speculate: [
      'specs/inference/STATE.md',
      'examples/inference_metadata/v3/20-qwen3_5-hybrid-speculative-decoding.yaml',
    ],
    diffusion: ['tests/fixtures/comfyui_workflows/txt2img_sd15/reference.json'],
    offload: [
      'docs/architecture/decisions/moe.md',
      'examples/inference_metadata/v3/25-gemma4-26b-a4b-moe-decoder.yaml',
    ],
    batching: ['examples/inference_metadata/v3/18-static-cache-indexed-scatter.yaml'],
    speech: ['crates/nxrt-engine/src/application/runner.rs'],
    layout: ['docs/architecture/TENSOR_BACKING_LIFETIME.md'],
  }
  return [...new Set([s.source, ...(extra[s.id] || [])])]
    .map((path) => '<a target="_blank" rel="noopener" href="' + url + path + '">' + path + ' ↗</a>')
    .join('<br>')
}
function notes() {
  const s = slides[index]
  openPanel(
    '<small>' +
      s.status +
      ' · ' +
      chapters[s.chapter - 1] +
      '</small><h2>' +
      s.title +
      '</h2><p>' +
      s.lead +
      '</p><p>' +
      s.why +
      '</p><pre>' +
      esc(s.code) +
      '</pre>' +
      s.trace.map(([k, t]) => '<p><b>' + k + '</b>　' + t + '</p>').join('') +
      '<small>Check the claim</small><p>' +
      s.proof +
      '</p>' +
      sources(s),
  )
}
const keywords = {
  pages: 'paged attention page table kv cache',
  speculate: 'speculative decoding draft',
  batching: 'continuous batching',
  offload: 'expert offloading MoE',
  parallel: 'expert parallelism',
  speech: 'streaming ASR recognition',
  diffusion: 'stable diffusion',
  layout: 'zero copy view strides',
  ep: 'graph optimization execution provider',
  fusion: 'graph fusion',
  fork: 'copy-on-write COW',
}
function toc() {
  openPanel(
    '<small>Inside Inference</small><h2>Choose a reading path</h2><div class="paths">' +
      Object.keys(readings)
        .map(
          (name, i) =>
            '<button data-deck="' +
            i +
            '" class="' +
            (i === deck ? 'chosen' : '') +
            '">' +
            name +
            '</button>',
        )
        .join('') +
      '</div><input type="search" id="find" aria-label="Search chapters" placeholder="Search topics, e.g. paged attention"><div id="results"></div><div id="directory">' +
      parts
        .map(
          (name, p) =>
            '<h3>' +
            roman[p] +
            '　' +
            name +
            '</h3><div class="toc">' +
            chapters
              .map((chapter, k) =>
                part(k + 1) !== p
                  ? ''
                  : '<div><small>' +
                    pad(k + 1) +
                    ' / ' +
                    chapter +
                    '</small>' +
                    all
                      .filter((s) => s.chapter === k + 1)
                      .map((s) => '<button data-go="' + s.id + '">' + s.title + '</button>')
                      .join('') +
                    '</div>',
              )
              .join('') +
            '</div>',
        )
        .join('') +
      '</div>',
  )
  $('#find').oninput = (e) => {
    const q = e.target.value.toLowerCase().trim()
    $('#directory').hidden = Boolean(q)
    const list = all.filter((s) =>
      [s.title, s.lead, keywords[s.id], chapters[s.chapter - 1], s.code, s.why]
        .join(' ')
        .toLowerCase()
        .includes(q),
    )
    $('#results').innerHTML = q
      ? list
          .map(
            (s) =>
              '<button data-go="' + s.id + '">' + pad(s.chapter) + '　' + s.title + '</button>',
          )
          .join('') || 'No matching pages. Try a component or technique.'
      : ''
  }
}
function help() {
  openPanel(
    '<small>Presentation controls</small><h2>Explore at your pace</h2><p>← → · Previous or next page<br>Space / Page Down · Next explanation<br>Page Up · Previous explanation<br>↑ ↓ · Change chapter<br>P · Autoplay or pause<br>F · Fullscreen<br>N · Read the full page and sources<br>R · Replay this page<br>Esc · Chapter index</p><p>Open Chapters to choose a shorter reading path. Drag a spatial model to rotate it. Copy the URL to share a page and step. All experiments are local teaching examples.</p>',
  )
}
function play(on) {
  clearInterval(timer)
  timer = null
  if (on) timer = setInterval(() => advance(1, true), 12500)
  $('#play').innerHTML = '<i data-lucide="' + (on ? 'pause' : 'play') + '"></i>'
  if ($('#tourPlay')) $('#tourPlay').textContent = on ? 'Ⅱ' : '▶'
  $('#play').ariaLabel = on ? 'Pause presentation' : 'Play presentation'
  icons()
}
function advance(d, auto = false) {
  const v = step + d
  if (slides[index].trace[v]) go(index, v, auto)
  else if (slides[index + d]) go(index + d, d > 0 ? 0 : slides[index - 1].trace.length - 1, auto)
  else play(false)
}
function go(n, v = 0, auto = false, force = false, spatial = tour.reading()) {
  if (!spatial) tour.hide()
  if (!auto && timer) play(false)
  n = Math.max(0, Math.min(slides.length - 1, n))
  const s = slides[n],
    home = s.id === 'inside',
    p = part(s.chapter)
  const hasLab = supported.has(s.id)
  if (n !== index || force || !mode) {
    mode = hasLab ? 'lab' : 'read'
    window.scrollTo(0, 0)
  }
  index = n
  step = Number.isInteger(v) && s.trace[v] ? v : 0
  history.replaceState(null, '', '#/' + s.id + '/' + step + (deck ? '/' + deck : ''))
  if (spatial) {
    tour.chapter(s, step, index, slides.length)
    history.replaceState(null, '', '#/tour/' + s.id + '/' + step + '/' + deck)
    if (timer) $('#tourPlay').textContent = 'Ⅱ'
    return
  }
  const art = $('article')
  art.className = home ? 'hero' : ''
  art.innerHTML =
    '<button class="tag" id="browse">' +
    roman[p] +
    '　' +
    parts[p] +
    '　/　' +
    pad(s.chapter) +
    '</button><h1>' +
    s.title +
    '</h1><p>' +
    s.lead +
    '</p>' +
    (home
      ? '<div class="actions"><button class="selected" id="begin">Begin reading <i data-lucide="arrow-right"></i></button><button id="overview">Explore chapters</button></div>'
      : '<p class="why">' + s.why + '</p>') +
    '<div class="trace">' +
    s.trace
      .map(
        ([name], k) =>
          '<button data-choice="' +
          k +
          '" aria-pressed="' +
          (step === k) +
          '">' +
          name +
          '</button>',
      )
      .join('') +
    '</div><div id="explain">' +
    s.trace[step][1] +
    '</div>'
  const surface = $('#stage')
  surface.classList.toggle('text', mode === 'read')
  $('#switch').innerHTML =
    (hasLab
      ? '<button id="switchMode">' +
        (mode === 'lab' ? 'Read contract' : 'Explore in 3D') +
        ' ↗</button>'
      : '') +
    '<span>' +
    s.status +
    '</span>'
  const snippets = {
    bindings: [
      'step:\n  slots:\n    cache: {type: pkg.nxrt.state.KVCache, successor: true}',
      'components:\n  step: {component: decoder, slots: {cache: history}}\n  select: greedy',
      s.code,
    ],
    diffusion: [
      'component: latent_noise\noutputs: {noise: diffusion.noise, next_offset: diffusion.rng_offset}',
      'component: denoiser\ninputs:\n  sample: diffusion.model_input\n  timestep: diffusion.timestep\n  encoder_hidden_states: conditioning.conditional',
      s.code,
      'component: vae_decoder\ninputs: {latent: latent_state}\noutputs: {image: vae.image}',
    ],
    fusion: [
      s.code,
      'One legal private candidate\nR = {MatMul, Add, Gelu}\nPreserve X, W, bias → Y',
      'Illustrative prepared plan\nR → packed W + kernel binding\nGuard input shape and scratch extent',
      'Illustrative execution\nBind X, packed W, bias and Y\nDispatch → fence → retire scratch',
    ],
  }
  $('#paper').innerHTML =
    '<small>Working example</small><pre>' +
    esc(snippets[s.id]?.[step] ?? s.code) +
    '</pre><small>Check the claim</small><p>' +
    s.proof +
    '</p>' +
    sources(s)
  if (s.id === 'capabilities') {
    const table = document.createElement('table')
    table.innerHTML =
      '<thead><tr><th>Component</th><th>CPU</th><th>GPU</th><th>ANE</th></tr></thead><tbody>' +
      ['text_encoder', 'denoiser', 'vae_decoder']
        .map(
          (name, i) =>
            '<tr><td>' +
            name +
            '</td>' +
            ['CPU', 'GPU', 'ANE']
              .map(
                (device, j) =>
                  '<td><button data-offer="' +
                  i +
                  j +
                  '">' +
                  (i === 1 && j === 2 ? 'Partial' : 'Yes') +
                  '</button></td>',
              )
              .join('') +
            '</tr>',
        )
        .join('') +
      '</tbody>'
    const detail = document.createElement('p')
    detail.textContent = 'Select a simulated offer to inspect its conditions.'
    table.onclick = (e) => {
      const key = e.target.dataset.offer
      if (!key) return
      const [i, j] = [...key].map(Number)
      detail.textContent =
        ['CPU', 'GPU', 'ANE'][j] +
        ' · ' +
        ['text_encoder', 'denoiser', 'vae_decoder'][i] +
        ' — ' +
        (key === '12'
          ? 'One dynamic extent is unproven. Require a guarded specialization or assign the uncovered operation elsewhere.'
          : [
              'Assume an available kernel for these types and shapes. Include host memory in the admission check.',
              'Assume an eligible region. Check device buffers, layout and transfer cost before choosing it.',
              'This teaching variant has a bounded shape. Validate padding and the device budget before use.',
            ][j])
    }
    $('#paper pre').replaceWith(table, detail)
  }
  canvas.show(mode === 'lab' ? s.id : null, step)
  $('#count').innerHTML = '<em>' + pad(index + 1) + '</em> / ' + pad(slides.length)
  $('#chapter').textContent = pad(s.chapter) + '　' + chapters[s.chapter - 1]
  $('#prev').disabled = !index
  $('#next').disabled = index === slides.length - 1
  $('nav').innerHTML = [...new Set(slides.map((s) => s.chapter))]
    .map((c) => {
      const group = slides.filter((s) => s.chapter === c)
      return (
        '<button title="' +
        chapters[c - 1] +
        '" aria-label="' +
        chapters[c - 1] +
        '" data-go="' +
        group[0].id +
        '" style="--v:' +
        (100 * group.filter((s) => slides.indexOf(s) <= index).length) / group.length +
        '%"></button>'
      )
    })
    .join('')
  icons()
}
function choose(i) {
  deck = Object.values(readings)[i] ? i : 0
  slides = Object.values(readings)[deck]
}
function open(id, v = 0) {
  if (!slides.some((s) => s.id === id)) choose(0)
  go(
    slides.findIndex((s) => s.id === id),
    v,
    false,
    true,
  )
}
function route() {
  const [, id, k, d] = location.hash.split('/')
  if (!id) return enter()
  if (id === 'world') {
    play(false)
    return tour.show(k, d)
  }
  if (id === 'tour') {
    choose(Number(location.hash.split('/')[4]))
    return go(
      slides.findIndex((s) => s.id === k),
      Number(d),
      false,
      true,
      true,
    )
  }
  choose(Number(d))
  open(id, Number(k))
}
document.addEventListener('click', (e) => {
  const b = e.target.closest('button')
  if (!b) return
  const { go: id, choice, deck: path } = b.dataset
  if (id) {
    modal.close()
    if (document.body.classList.contains('exploring')) {
      choose(0)
      go(
        all.findIndex((s) => s.id === id),
        0,
        false,
        true,
        true,
      )
    } else open(id)
  }
  if (path !== undefined) {
    modal.close()
    choose(Number(path))
    go(0, 0, false, true, document.body.classList.contains('exploring'))
  }
  if (b.id === 'tourPlay') return play(!timer)
  if (choice !== undefined) go(index, Number(choice))
  if (tour.reading() && ['prev', 'next'].includes(b.dataset.action))
    return go(index + (b.dataset.action === 'prev' ? -1 : 1))
  const action = {
    returnWorld: () => go(index, step, false, true, true),
    book: () => {
      choose(0)
      go(0, 0, false, true, true)
    },
    notesWorld: notes,
    prev: () => go(index - 1),
    next: () => go(index + 1),
    brand: () => enter(),
    play: () => play(!timer),
    begin: () => go(index + 1),
    overview: toc,
    browse: toc,
    index: toc,
    help,
    close: () => modal.close(),
    notes,
    switchMode: () => {
      mode = mode === 'lab' ? 'read' : 'lab'
      go(index, step)
    },
    full: () =>
      document.fullscreenElement
        ? document.exitFullscreen()
        : document.documentElement.requestFullscreen?.().catch(help),
    reset: () => canvas.reset(),
    plus: () => canvas.scale(1.12),
    minus: () => canvas.scale(0.89),
  }
  action[b.id]?.()
})
document.addEventListener('keydown', (e) => {
  if (modal.open || e.altKey || e.ctrlKey || e.metaKey || e.target.matches('input')) return
  if (e.target.matches('select')) return
  const k = e.key.toLowerCase()
  if (document.body.classList.contains('exploring') && !tour.reading()) {
    if (tour.key(k)) e.preventDefault()
    else if (k === 'f') $('#full').click()
    else if (k === '?') help()
    return
  }
  if (k === ' ' && e.target.matches('button:focus-visible')) return
  const jump = (d) => {
    let j = index
    while (slides[j]?.chapter === slides[index].chapter) j += d
    if (slides[j]) go(slides.findIndex((s) => s.chapter === slides[j].chapter))
  }
  const fn = {
    arrowright: () => go(index + 1),
    ' ': () => advance(1),
    pagedown: () => advance(1),
    arrowleft: () => go(index - 1),
    pageup: () => advance(-1),
    arrowup: () => jump(-1),
    arrowdown: () => jump(1),
    escape: toc,
    f: () => $('#full').click(),
    p: () => play(!timer),
    n: notes,
    r: () => {
      canvas.reset()
      go(index)
    },
    '?': help,
  }[k]
  if (fn) {
    e.preventDefault()
    fn()
  }
})
window.onhashchange = route
play(false)
route()
document.querySelector('#stage').addEventListener('explore', (e) => open(e.detail))
