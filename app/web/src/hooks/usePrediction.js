import { useEffect, useRef, useState } from 'react'
import { buildPatientPayload } from '../patient.js'

const initialForm = {
  Age: '', Sex: '', ChestPainType: '', RestingBP: '', Cholesterol: '',
  FastingBS: '', RestingECG: '', MaxHR: '', ExerciseAngina: '',
  Oldpeak: '', ST_Slope: '',
}

export default function usePrediction() {
  const [form, setForm] = useState(initialForm)
  const [requestStatus, setRequestStatus] = useState('idle')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const requestController = useRef(null)
  const feedbackRef = useRef(null)

  useEffect(() => {
    return () => {
      const pendingRequest = requestController.current
      requestController.current = null
      pendingRequest?.abort()
    }
  }, [])

  useEffect(() => {
    if (requestStatus === 'success' || requestStatus === 'error') {
      feedbackRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }
  }, [requestStatus])

  function handleChange(event) {
    const { name, value } = event.target
    requestController.current?.abort()
    requestController.current = null
    setForm((current) => ({ ...current, [name]: value }))
    setResult(null)
    setError('')
    setRequestStatus('idle')
  }

  async function handleSubmit(event) {
    event.preventDefault()
    setResult(null)
    setError('')
    setRequestStatus('loading')

    const controller = new AbortController()
    requestController.current = controller
    const timeout = setTimeout(() => controller.abort(), 15000)

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(buildPatientPayload(form)),
        signal: controller.signal,
      })

      if (response.status === 503) {
        throw new Error('O modelo de análise ainda não está configurado na API. Tente novamente mais tarde.')
      }
      if (response.status === 422) {
        throw new Error('Algum dado não foi aceito pela API. Revise os campos e tente novamente.')
      }
      if (!response.ok) throw new Error('Não foi possível concluir a análise. Tente novamente.')

      const data = await response.json()
      if (
        (data.HeartDisease !== 0 && data.HeartDisease !== 1) ||
        typeof data.probability !== 'number' ||
        data.probability < 0 ||
        data.probability > 1
      ) {
        throw new Error('A API retornou um resultado inesperado. Tente novamente.')
      }

      setResult({
        heartDisease: data.HeartDisease,
        probability: data.probability,
        threshold: typeof data.threshold === 'number' ? data.threshold : 0.4172,
      })
      setRequestStatus('success')
    } catch (caughtError) {
      if (requestController.current !== controller) return
      setError(caughtError.name === 'AbortError'
        ? 'A solicitação demorou mais que o esperado. Tente novamente.'
        : caughtError.message)
      setRequestStatus('error')
    } finally {
      clearTimeout(timeout)
      if (requestController.current === controller) requestController.current = null
    }
  }

  return { form, requestStatus, result, error, feedbackRef, handleChange, handleSubmit }
}
