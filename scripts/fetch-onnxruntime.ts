import { execFile } from 'node:child_process'
import { createHash } from 'node:crypto'
import { copyFile, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { promisify } from 'node:util'

/** Run by Node.js directly, before the first compilation: keep it free of project imports. */
const version = '1.31.1'
const archives: Record<string, { name: string; sha256: string }> = {
  x64: { name: 'x64', sha256: 'c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9' },
  arm64: { name: 'aarch64', sha256: '5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78' },
}
const vendor = 'vendor/onnxruntime'
const library = 'libonnxruntime.so.1'

async function main() {
  const archive = archives[process.arch]
  if (process.platform !== 'linux' || !archive) throw new Error('Expected a Linux x64 or ARM64 build host')
  const stamp = join(vendor, 'archive.sha256')
  if ((await readFile(stamp, 'utf8').catch(() => '')) !== archive.sha256) {
    const folder = `onnxruntime-linux-${archive.name}-${version}`
    const response = await fetch(`https://github.com/microsoft/onnxruntime/releases/download/v${version}/${folder}.tgz`)
    if (!response.ok) throw new Error(`ONNX Runtime download failed: HTTP ${response.status}`)
    const data = Buffer.from(await response.arrayBuffer())
    const sha256 = createHash('sha256').update(data).digest('hex')
    if (sha256 !== archive.sha256) throw new Error(`Unexpected ONNX Runtime archive: ${sha256}`)

    const staging = await mkdtemp(join(tmpdir(), 'face-engine-onnxruntime-'))
    try {
      await writeFile(join(staging, 'archive.tgz'), data)
      await promisify(execFile)('tar', ['xzf', 'archive.tgz'], { cwd: staging })
      await rm(vendor, { recursive: true, force: true })
      await mkdir(vendor, { recursive: true })
      await copyFile(join(staging, folder, 'lib', library), join(vendor, library))
      await symlink(library, join(vendor, 'libonnxruntime.so'))
      await copyFile(join(staging, folder, 'LICENSE'), join(vendor, 'ONNX-Runtime-LICENSE'))
      await copyFile(join(staging, folder, 'ThirdPartyNotices.txt'), join(vendor, 'ONNX-Runtime-ThirdPartyNotices.txt'))
      await writeFile(stamp, archive.sha256)
    } finally {
      await rm(staging, { recursive: true, force: true })
    }
  }
  await mkdir('build', { recursive: true })
  await copyFile(join(vendor, library), join('build', library))
}

await main()
