import crypto from 'node:crypto'

function decodePart(part) {
  return JSON.parse(Buffer.from(part, 'base64url').toString('utf8'))
}

function unauthorized(message) {
  const err = new Error(message)
  err.status = 401
  err.failClosed = true
  return err
}

export function readBearer(req) {
  const header = req.headers.authorization || req.headers.Authorization || ''
  const match = String(header).match(/^Bearer\s+(.+)$/i)
  return match ? match[1].trim() : ''
}

export function validateJwtClaims(token, config, now = Math.floor(Date.now() / 1000)) {
  const parts = String(token || '').split('.')
  if (parts.length !== 3) throw unauthorized('JWT is missing or malformed')
  let header
  let payload
  try {
    header = decodePart(parts[0])
    payload = decodePart(parts[1])
  } catch {
    throw unauthorized('JWT is missing or malformed')
  }
  if (!header.alg || header.alg === 'none') throw unauthorized('JWT algorithm is not allowed')
  if (payload.exp && now >= Number(payload.exp)) throw unauthorized('JWT is expired')
  if (payload.nbf && now < Number(payload.nbf)) throw unauthorized('JWT is not yet valid')
  const audience = config.entraAudience
  if (audience) {
    const aud = payload.aud
    const ok = Array.isArray(aud) ? aud.includes(audience) : aud === audience
    if (!ok) throw unauthorized('JWT audience mismatch')
  }
  const issuer = config.entraIssuer || (config.entraTenantId ? `https://login.microsoftonline.com/${config.entraTenantId}/v2.0` : '')
  if (issuer && payload.iss !== issuer) throw unauthorized('JWT issuer mismatch')
  const allowedOid = String(config.entraAllowedOid || '').trim()
  const allowedUpn = String(config.entraAllowedUpn || '').trim().toLowerCase()
  const oid = String(payload.oid || payload.sub || '')
  const upn = String(payload.preferred_username || payload.upn || payload.email || '').toLowerCase()
  const oidOk = Boolean(allowedOid && oid === allowedOid)
  const upnOk = Boolean(allowedUpn && upn === allowedUpn)
  const allowedAccount = oidOk || upnOk
  // Michael's directory object in this tenant is a guest (#EXT#). Allow only that
  // one identity. Every other guest or B2B token is rejected.
  if (!allowedAccount && (payload.acct === 1 || payload.idp || payload.tidp)) {
    throw unauthorized('Guest or B2B tokens are not allowed')
  }
  if (allowedOid || allowedUpn) {
    if (!allowedAccount) throw unauthorized('JWT is not the allowed showcase account')
  }
  return { header, payload }
}

export function timingSafeEqualText(left, right) {
  const a = Buffer.from(String(left || ''))
  const b = Buffer.from(String(right || ''))
  if (a.length !== b.length) return false
  return crypto.timingSafeEqual(a, b)
}

export async function assertRequestJwt(req, config) {
  if (!config.requireJwt) return null
  const token = readBearer(req)
  if (!token) throw unauthorized('JWT required')
  return validateJwtClaims(token, config)
}
