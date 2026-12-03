import HeartIcon from './HeartIcon.jsx'

export function SiteHeader({ apiStatus }) {
  return (
    <header className="site-header">
      <div className="brand">
        <span className="brand-icon"><HeartIcon /></span>
        <span className="brand-name">Cardio<span>Insight</span></span>
      </div>
      <div className={`api-pill api-pill--${apiStatus}`} aria-live="polite">
        <span className="api-dot" />
        {apiStatus === 'checking' ? 'Verificando API' : apiStatus === 'connected' ? 'API conectada' : 'API indisponível'}
      </div>
    </header>
  )
}

export function Hero() {
  return (
    <section className="hero" aria-labelledby="page-title">
      <div className="hero-copy">
        <span className="eyebrow"><span className="eyebrow-line" /> ANÁLISE CARDÍACA</span>
        <h1 id="page-title">Entenda os dados.<br /><em>Cuide do coração.</em></h1>
        <p>Preencha as informações do paciente para analisar se os dados indicam presença de doença cardíaca.</p>
        <div className="hero-meta">
          <span className="meta-icon">↗</span>
          <span>Uma análise baseada em <strong>11 indicadores clínicos</strong></span>
        </div>
      </div>
      <div className="hero-art" aria-hidden="true">
        <div className="art-orbit art-orbit--outer" />
        <div className="art-orbit art-orbit--inner" />
        <div className="art-core"><HeartIcon /></div>
        <span className="art-spark art-spark--one" />
        <span className="art-spark art-spark--two" />
      </div>
    </section>
  )
}

export function SideColumn() {
  return (
    <aside className="side-column">
      <div className="info-card">
        <span className="info-icon" aria-hidden="true">✳</span>
        <h3>Como funciona</h3>
        <p>Os dados informados são enviados à API, que consulta o modelo para retornar uma classificação binária.</p>
        <div className="info-divider" />
        <div className="info-row"><span>01</span> Preencha os indicadores</div>
        <div className="info-row"><span>02</span> Solicite a análise</div>
        <div className="info-row"><span>03</span> Veja o resultado</div>
      </div>
      <div className="notice-card">
        <span aria-hidden="true">ⓘ</span>
        <p>Esta análise acadêmica não confirma um diagnóstico e não substitui a avaliação de um profissional de saúde.</p>
      </div>
    </aside>
  )
}

export function PredictionFeedback({ requestStatus, result, error, feedbackRef }) {
  const isPositive = result?.heartDisease === 1
  const probPercent = result ? (result.probability * 100).toFixed(1).replace('.', ',') : null
  const thresholdPercent = result ? (result.threshold * 100).toFixed(1).replace('.', ',') : null

  return (
    <>
      {requestStatus === 'error' && (
        <div className="feedback feedback--error" role="alert" ref={feedbackRef}>
          <span className="feedback-symbol" aria-hidden="true">!</span>
          <div><strong>Não foi possível concluir a análise</strong><p>{error}</p></div>
        </div>
      )}
      {requestStatus === 'success' && result && (
        <div className={`feedback feedback--result feedback--${isPositive ? 'positive' : 'negative'}`} role="status" aria-live="polite" ref={feedbackRef}>
          <span className="feedback-symbol" aria-hidden="true">{isPositive ? '!' : '✓'}</span>
          <div>
            <span className="result-kicker">
              RESULTADO DA ANÁLISE · HeartDisease = {result.heartDisease} · Probabilidade: {probPercent}%
            </span>
            <strong>{isPositive ? 'Presença de doença cardíaca indicada' : 'Ausência de doença cardíaca indicada'}</strong>
            <p>
              Probabilidade estimada de presença de doença cardíaca: <strong>{probPercent}%</strong> (limiar de triagem do modelo: {thresholdPercent}%).
              Este resultado serve apenas como apoio inicial e não substitui avaliação médica.
            </p>
          </div>
        </div>
      )}
    </>
  )
}

export function SiteFooter() {
  return (
    <footer className="site-footer">Projeto acadêmico de inteligência artificial <span>·</span> Análise de doença cardíaca</footer>
  )
}
