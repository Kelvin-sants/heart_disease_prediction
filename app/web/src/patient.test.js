import test from 'node:test'
import assert from 'node:assert/strict'

import { buildPatientPayload } from './patient.js'

test('converte os campos numéricos e envia apenas as 11 colunas do schema', () => {
  const form = {
    Age: '40', Sex: 'M', ChestPainType: 'ATA', RestingBP: '140',
    Cholesterol: '289', FastingBS: '0', RestingECG: 'Normal',
    MaxHR: '172', ExerciseAngina: 'N', Oldpeak: '-0.5', ST_Slope: 'Up',
    CampoExtra: 'ignorar',
  }

  assert.deepEqual(buildPatientPayload(form), {
    Age: 40, Sex: 'M', ChestPainType: 'ATA', RestingBP: 140,
    Cholesterol: 289, FastingBS: 0, RestingECG: 'Normal',
    MaxHR: 172, ExerciseAngina: 'N', Oldpeak: -0.5, ST_Slope: 'Up',
  })
})

test('não converte um campo obrigatório vazio em zero', () => {
  assert.throws(() => buildPatientPayload({ Age: '' }), /Age/)
})
