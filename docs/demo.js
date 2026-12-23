const $ = (s) => document.querySelector(s),
  panel = $('#controls'),
  out = $('#out')
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => '&#' + c.charCodeAt(0) + ';')
function field(key, label, value, options) {
  let elem = Array.isArray(options)
    ? '<select>' +
      options
        .map(
          (x) =>
            '<option ' +
            (value === x ? 'selected' : '') +
            '>' +
            esc(x) +
            '</option>',
        )
        .join('') +
      '</select>'
    : options === 'area'
      ? '<textarea maxlength="12000">' + esc(value) + '</textarea>'
      : '<input ' +
        (options
          ? 'type="range" min="' +
            options.min +
            '" max="' +
            options.max +
            '" step="' +
            (options.step || 1) +
            '"'
          : 'maxlength="90"') +
        ' value="' +
        esc(value) +
        '">'
  const el = document.createElement('label')
  el.innerHTML =
    label + (options?.min != null ? '<output></output>' : '') + elem
  panel.append(el)
  const input = el.lastElementChild
  input.id = key
  input.oninput = () => {
    if (el.querySelector('output'))
      el.querySelector('output').value = input.value
    render()
  }
  if (el.querySelector('output')) el.querySelector('output').value = input.value
}
const slider = (key, label, v, min, max, step = 1) =>
  field(key, label, v, { min, max, step })
const val = (k) => $('#' + k).value,
  num = (k) => +val(k)
const hero = (t, v) =>
  '<small>' + esc(t) + '</small><strong>' + esc(v) + '</strong>'
const bar = (label, x, max = 100, display = x) =>
  '<div class="line"><span>' +
  esc(label) +
  '</span><span>' +
  esc(display) +
  '</span></div><i><b style="width:' +
  Math.min(100, Math.max(0, (100 * x) / (max || 1))) +
  '%"></b></i>'
const button = (label, fn, host = panel) => {
  let b = document.createElement('button')
  b.textContent = label
  b.onclick = fn
  host.append(b)
  return b
}
const sum = (a) => a.reduce((x, y) => x + y, 0)
function rng(seed) {
  return () =>
    (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296
}
function graph(arrays) {
  const lo = Math.min(...arrays.flat()),
    hi = Math.max(...arrays.flat())
  return (
    '<svg viewBox="0 0 500 170" role="img" aria-label="Series from first to last observation">' +
    [20, 85, 150]
      .map((y) => '<path stroke="#39505e" d="M0 ' + y + 'h500"/>')
      .join('') +
    arrays
      .map(
        (a, i) =>
          '<polyline fill="none" stroke="' +
          ['#96efd1', '#ffb684', '#9db5ff'][i] +
          '" stroke-width="3" points="' +
          a
            .map((x, j) =>
              [
                5 + (490 * j) / Math.max(1, a.length - 1),
                150 - (130 * (x - lo)) / (hi - lo || 1),
              ].join(','),
            )
            .join(' ') +
          '"/>',
      )
      .join('') +
    '</svg>'
  )
}
$('#reset').onclick = () => location.reload()

async function loadWeights() {
  const tools = document.querySelectorAll('#book button')
  tools.forEach((b) => (b.disabled = true))
  for (;;) {
    out.textContent =
      'Loading the 4.9 MiB classifier… Your photo stays on this device.'
    try {
      const response = await fetch('alex.f32')
      if (!response.ok) throw Error()
      const data = await response.arrayBuffer()
      if (data.byteLength !== 5180200) throw Error()
      tools.forEach((b) => (b.disabled = false))
      return new Float32Array(data)
    } catch {
      out.textContent = 'The model could not be loaded. Check your connection. '
      await new Promise((resolve) =>
        button('Retry model download', resolve, out),
      )
    }
  }
}
const weights = await loadWeights()
const names = [
  'Airplane',
  'Automobile',
  'Bird',
  'Cat',
  'Deer',
  'Dog',
  'Frog',
  'Horse',
  'Ship',
  'Truck',
]
panel.innerHTML =
  '<label>Image file<input id="pic" type="file" accept="image/png,image/jpeg,image/webp"></label><canvas id="image" width="32" height="32" style="image-rendering:pixelated"></canvas>'
const ctx = $('#image').getContext('2d', { willReadFrequently: true })
ctx.fillStyle = '#93bade'
ctx.fillRect(0, 0, 32, 32)
ctx.fillStyle = '#29587b'
ctx.fillRect(0, 20, 32, 12)
ctx.fillStyle = '#f8ebc2'
ctx.fillRect(5, 17, 23, 5)
ctx.fillRect(12, 12, 8, 5)
ctx.fillRect(15, 9, 2, 4)
$('#pic').onchange = async (e) => {
  if (!e.target.files.length) return
  try {
    const img = await createImageBitmap(e.target.files[0])
    ctx.drawImage(img, 0, 0, 32, 32)
    img.close()
    render()
  } catch {
    out.textContent = 'Choose a valid JPEG, PNG or WebP image.'
  }
}
slider('exposure', 'Input brightness (%)', 100, 20, 200, 5)
function render() {
  const pixels = ctx.getImageData(0, 0, 32, 32).data
  let x = Float32Array.from({ length: 3072 }, (_, i) => {
    const c = i >> 10
    return (
      (Math.min(255, (pixels[(i % 1024) * 4 + c] * num('exposure')) / 100) /
        255 -
        [0.4914, 0.4822, 0.4465][c]) /
      [0.2023, 0.1994, 0.201][c]
    )
  })
  let offset = 0,
    n = 32,
    channels = 3
  function conv(k, pool) {
    const size = n * n,
      y = new Float32Array(k * size),
      bias = offset + k * channels * 9
    for (let c = 0; c < k; c++) {
      for (let i = 0; i < channels; i++)
        for (let a = -1; a <= 1; a++)
          for (let b = -1; b <= 1; b++) {
            const w = weights[offset++]
            for (let row = Math.max(0, -a); row < n - Math.max(0, a); row++)
              for (let col = Math.max(0, -b); col < n - Math.max(0, b); col++) {
                let j = row * n + col
                y[c * size + j] += w * x[i * size + j + a * n + b]
              }
          }
      for (let j = c * size; j < (c + 1) * size; j++)
        y[j] = Math.max(0, y[j] + weights[bias + c])
    }
    offset += k
    channels = k
    if (pool) {
      n /= 2
      x = Float32Array.from({ length: k * n * n }, (_, i) => {
        const j = 4 * n * Math.floor(i / n) + 2 * (i % n)
        return Math.max(y[j], y[j + 1], y[j + 2 * n], y[j + 2 * n + 1])
      })
    } else x = y
  }
  function dense(k, relu) {
    const y = new Float32Array(k)
    for (let i = 0; i < k; i++) {
      let v = 0
      for (let j = 0; j < x.length; j++) v += x[j] * weights[offset++]
      y[i] = v
    }
    for (let i = 0; i < k; i++) {
      y[i] += weights[offset++]
      if (relu) y[i] = Math.max(0, y[i])
    }
    x = y
  }
  conv(32, true)
  conv(64, true)
  conv(128, false)
  conv(128, true)
  dense(512, true)
  dense(10, false)
  if (offset !== weights.length) throw Error('Invalid network')
  const z = Array.from(x, (v) => Math.exp(v - Math.max(...x)))
  const ranks = names
    .map((name, i) => [name, (100 * z[i]) / sum(z)])
    .sort((a, b) => b[1] - a[1])
  out.innerHTML =
    hero('Top class · 32 × 32 RGB', ranks[0][0]) +
    ranks.map(([k, v]) => bar(k, v, 100, v.toFixed(3) + '%')).join('')
  out.innerHTML +=
    '<p>Top two spread · ' +
    (ranks[0][1] - ranks[1][1]).toFixed(2) +
    ' percentage points</p><small>Preview shows the source before brightness adjustment.</small>'
}

render()
