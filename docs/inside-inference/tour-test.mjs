import { walk, pricePlan } from './walkthrough.js'
import { slides } from './atlas.js'
import { readingViews } from './camera.js'
import { program, denoiserGraph } from './program.js'
import { readFileSync } from 'node:fs'
for (const s of slides) assert.ok(readingViews[s.id], s.id)
const raw = (f) => readFileSync('examples/' + f, 'utf8')
assert.equal(program(raw('28-sd15-guided.yaml'), 'sd', 4).events.length, 38)
assert.equal(
  program(raw('30-ace-music-streaming.yaml'), 'ace', 4).events.filter((e) => e.name === 'dit_step')
    .length,
  4,
)
assert.equal(
  program(raw('generate.yaml'), 'code', 4).events.filter((e) => e.name === 'decoder').length,
  4,
)
assert.deepEqual(denoiserGraph(raw('denoiser.txt')).edges, [
  [0, 1],
  [2, 3],
  [4, 5],
  [1, 5],
  [5, 6],
  [3, 6],
])
import { chromium } from 'playwright-core'
import { mkdirSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import assert from 'node:assert/strict'
mkdirSync('shots', { recursive: true })
const browser = await chromium.launch({
  channel: 'chrome',
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader'],
})
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 900 },
    reducedMotion: 'reduce',
    offline: true,
  })
  const errors = []
  page.on('pageerror', (e) => {
    errors.push(e)
    console.log(e)
  })
  page.on('console', (m) => {
    if (m.type() === 'error') {
      errors.push(m.text())
      console.log(m.text())
    }
  })
  page.setDefaultTimeout(5000)
  await page.goto(pathToFileURL('dist/Inside-Inference.html').href)
  const shot = async (name) => {
    await page.waitForTimeout(340)
    await page.screenshot({ path: 'shots/world-' + name + '.png' })
    console.log(name)
  }
  const click = async (action) =>
    page
      .locator('[data-action="' + action + '"]:visible')
      .first()
      .click()
  await shot('landing')
  assert.deepEqual(pricePlan(4, false), { local: 22, mixed: 21, transfer: 1, encoder: 2 })
  assert.equal(pricePlan(4, true).encoder, 1)
  await click('trace')
  const scene = await page.locator('#worldCanvas canvas').elementHandle()
  for (const [i, step] of walk.entries()) {
    readFileSync('../../' + step.source)
    assert.equal(await page.innerText('#inspector h2'), step.title)
    await click('compare')
    assert.ok((await page.innerText('#inspector')).includes(step.results[1]))
    assert.ok(await scene.evaluate((el) => el.isConnected))
    if (step.place === 'session')
      assert.ok(await page.getByText('partial ↗', { exact: true }).isVisible())
    if (step.place === 'workflow' && !step.model)
      assert.match(await page.innerText('#inspector'), /conditioning.conditional/)
    if (step.model === 'ace')
      assert.equal(await page.getAttribute('#worldCanvas', 'data-event'), 'dit_step')
    await shot('trace' + i)
    await click('compare')
    await page.keyboard.press('ArrowRight')
  }
  await page.click('#brand')
  await click('overview')
  await shot('overview')
  for (const place of [
    'package',
    'workflow',
    'tensor',
    'graph',
    'session',
    'placement',
    'provider',
    'kernel',
    'memory',
    'cluster',
  ]) {
    await click(place)
    await shot(place)
  }
  await click('workflow')
  await page.getByRole('button', { name: 'Denoiser', exact: true }).click()
  assert.match(await page.innerText('.yaml'), /component: denoiser/)
  await shot('source')
  await click('follow')
  await click('placement')
  await click('gpu')
  assert.doesNotMatch(await page.innerText('#inspector .fact:nth-of-type(2)'), /GPU/)
  await click('provider')
  await click('kernel')
  assert.match(await page.innerText('#inspector'), /Host routine/)
  await click('memory')
  await click('paging')
  await click('prev')
  assert.equal(await page.getAttribute('#explorer', 'data-place'), 'kernel')
  await page.selectOption('#modelPick', 'ace')
  await shot('ace')
  await page.selectOption('#modelPick', 'code')
  await shot('code')
  await click('run')
  await page.waitForFunction(() => Number(document.querySelector('#time').value) > 0)
  await click('run')
  await page.click('#book')
  await shot('search')
  await page.keyboard.press('ArrowRight')
  assert.match(page.url(), /tour\/feasible/)
  for (const s of slides) {
    await page.evaluate((id) => (location.hash = '/tour/' + id + '/0'), s.id)
    await page.waitForFunction(
      (title) => document.querySelector('#inspector h2')?.innerText === title,
      s.title,
    )
  }
  await page.click('#brand')
  await page.setViewportSize({ width: 390, height: 844 })
  await shot('phone')
  await click('overview')
  await shot('phone-open')
  await click('trace')
  await page.keyboard.press('ArrowRight')
  await click('compare')
  await page.reload()
  await page.waitForSelector('.tracing')
  assert.match(await page.innerText('#inspector'), /Invalid binding/)
  await shot('phone-trace')
  await click('free')
  await page.setViewportSize({ width: 1280, height: 720 })
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await click('workflow')
  await page.waitForFunction(
    () => document.querySelector('#worldCanvas').dataset.settled === 'true',
  )
  await shot('animated')
  const modelCanvas = await page.$('#worldCanvas canvas')
  await page.evaluate(() => {
    window.positions = []
    const el = document.querySelector('#worldCanvas')
    new MutationObserver(() => window.positions.push(el.dataset.camera)).observe(el, {
      attributes: true,
      attributeFilter: ['data-camera'],
    })
  })
  await click('graph')
  await page.waitForFunction(
    () => document.querySelector('#worldCanvas').dataset.settled === 'true',
  )
  await click('session1')
  await page.waitForFunction(
    () => document.querySelector('#worldCanvas').dataset.settled === 'true',
  )
  assert.ok(
    await modelCanvas.evaluate((el) => el === document.querySelector('#worldCanvas canvas')),
  )
  const frames = await page.evaluate(() => new Set(window.positions).size)
  console.log('Distinct camera positions in two moves', frames)
  assert.ok(frames > 4)
  await click('read')
  await page.waitForSelector('article h1')
  await page.click('#returnWorld')
  await page.waitForSelector('#explorer.guided')
  await page.click('#notesWorld')
  await page.waitForSelector('dialog[open]')
  await page.keyboard.press('Escape')
  await page.click('#notesWorld + button')
  await page.waitForSelector('article h1')
  console.log('World, guided edition, field notes and text round trip passed')
  assert.deepEqual(errors, [])
} finally {
  await browser.close()
}
