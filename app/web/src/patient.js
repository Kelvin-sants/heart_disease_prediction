const fields = [
  'Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol',
  'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina',
  'Oldpeak', 'ST_Slope',
]

const numericFields = new Set([
  'Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak',
])

export function buildPatientPayload(form) {
  const patient = {}

  for (const field of fields) {
    const value = form[field]
    if (value === undefined || value === null || String(value).trim() === '') {
      throw new Error(`Preencha ${field}.`)
    }

    if (numericFields.has(field)) {
      const number = Number(value)
      if (!Number.isFinite(number)) throw new Error(`Valor inválido para ${field}.`)
      patient[field] = number
    } else {
      patient[field] = value
    }
  }

  return patient
}
