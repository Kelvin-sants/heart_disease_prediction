import { useEffect, useState } from 'react'

export default function useApiStatus() {
  const [apiStatus, setApiStatus] = useState('checking')

  useEffect(() => {
    const controller = new AbortController()
    const timeout = setTimeout(() => controller.abort(), 5000)
    let active = true

    fetch('/api/health', { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok || (await response.json()).status !== 'ok') throw new Error('API indisponível')
        if (active) setApiStatus('connected')
      })
      .catch(() => {
        if (active) setApiStatus('disconnected')
      })
      .finally(() => clearTimeout(timeout))

    return () => {
      active = false
      controller.abort()
      clearTimeout(timeout)
    }
  }, [])

  return apiStatus
}
