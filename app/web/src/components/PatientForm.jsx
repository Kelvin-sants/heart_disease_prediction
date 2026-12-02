const options = {
  Sex: [
    ['F', 'Feminino'], ['M', 'Masculino'],
  ],
  ChestPainType: [
    ['ASY', 'Assintomática (ASY)'],
    ['ATA', 'Angina atípica (ATA)'],
    ['NAP', 'Dor não anginosa (NAP)'],
    ['TA', 'Angina típica (TA)'],
  ],
  FastingBS: [
    ['0', 'Não'], ['1', 'Sim'],
  ],
  RestingECG: [
    ['Normal', 'Normal'],
    ['ST', 'Alteração de ST (ST)'],
    ['LVH', 'Hipertrofia ventricular esquerda (LVH)'],
  ],
  ExerciseAngina: [
    ['N', 'Não'], ['Y', 'Sim'],
  ],
  ST_Slope: [
    ['Up', 'Ascendente (Up)'],
    ['Flat', 'Plano (Flat)'],
    ['Down', 'Descendente (Down)'],
  ],
}

function Field({ name, label, hint, value, onChange, children, ...inputProps }) {
  return (
    <div className="field">
      <label htmlFor={name}>{label}</label>
      {children ? (
        <div className="select-wrap">
          <select id={name} name={name} value={value} onChange={onChange} required>
            <option value="" disabled>Selecione uma opção</option>
            {children}
          </select>
        </div>
      ) : (
        <input id={name} name={name} type="number" value={value} onChange={onChange} required {...inputProps} />
      )}
      {hint && <span className="field-hint">{hint}</span>}
    </div>
  )
}

function SelectField({ name, label, hint, value, onChange }) {
  return (
    <Field name={name} label={label} hint={hint} value={value} onChange={onChange}>
      {options[name].map(([optionValue, optionLabel]) => (
        <option key={optionValue} value={optionValue}>{optionLabel}</option>
      ))}
    </Field>
  )
}

function FormSection({ number, title, description, children }) {
  return (
    <section className="form-section">
      <div className="section-heading">
        <span className="section-number">{number}</span>
        <div>
          <h3>{title}</h3>
          <p>{description}</p>
        </div>
      </div>
      <div className="fields-grid">{children}</div>
    </section>
  )
}

export default function PatientForm({ form, onChange, onSubmit, requestStatus }) {
  const selection = (name, label, hint) => (
    <SelectField name={name} label={label} hint={hint} value={form[name]} onChange={onChange} />
  )
  const number = (name, label, hint, props) => (
    <Field name={name} label={label} hint={hint} value={form[name]} onChange={onChange} {...props} />
  )

  return (
    <section className="form-card" aria-labelledby="form-title">
      <div className="form-card-header">
        <div>
          <span className="card-kicker">FORMULÁRIO DO PACIENTE</span>
          <h2 id="form-title">Dados para predição</h2>
          <p>Preencha todos os campos para consultar o modelo.</p>
        </div>
        <span className="field-count">11 campos</span>
      </div>

      <form onSubmit={onSubmit}>
        <FormSection number="01" title="Informações básicas" description="Dados gerais do paciente.">
          {number('Age', 'Idade', 'Em anos', { min: 1, step: 1, placeholder: 'Ex.: 40' })}
          {selection('Sex', 'Sexo', 'Conforme registrado na base')}
        </FormSection>

        <FormSection number="02" title="Medidas clínicas" description="Indicadores coletados em repouso e durante os exames.">
          {number('RestingBP', 'Pressão arterial em repouso', 'mmHg', { min: 0, step: 1, placeholder: 'Ex.: 140' })}
          {number('Cholesterol', 'Colesterol', 'mg/dL', { min: 0, step: 1, placeholder: 'Ex.: 289' })}
          {selection('FastingBS', 'Glicemia em jejum acima de 120 mg/dL?')}
          {selection('RestingECG', 'Eletrocardiograma em repouso')}
          {number('MaxHR', 'Frequência cardíaca máxima', 'Batimentos por minuto', { min: 1, step: 1, placeholder: 'Ex.: 172' })}
        </FormSection>

        <FormSection number="03" title="Sintomas e esforço" description="Características da dor e resposta ao exercício.">
          {selection('ChestPainType', 'Tipo de dor no peito')}
          {selection('ExerciseAngina', 'Angina induzida por exercício?')}
          {number('Oldpeak', 'Depressão do ST (Oldpeak)', 'Valor medido no exame', { step: 'any', placeholder: 'Ex.: 0.0' })}
          {selection('ST_Slope', 'Inclinação do segmento ST')}
        </FormSection>

        <div className="form-footer">
          <p>Os dados preenchidos serão enviados à API para a predição.</p>
          <button type="submit" disabled={requestStatus === 'loading'}>
            {requestStatus === 'loading' ? 'Analisando...' : 'Ver resultado'}
            <span aria-hidden="true">→</span>
          </button>
        </div>
      </form>
    </section>
  )
}
