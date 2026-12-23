import json
import numpy as np
from pathlib import Path
rng = np.random.default_rng(20261111)
N = 100000
rho = .8
sigma = .5
v = 1 + sigma**2
s = rng.choice(np.array([-1., 1.]), size=N)
w1 = rng.standard_normal(N)
w2 = s*rho*w1 + np.sqrt(1-rho**2)*rng.standard_normal(N)
y = w1 + sigma*rng.standard_normal(N)
rows = []
for J in [0, 1, 2, 4, 8, 16, 32]:
    u = rng.standard_normal((N, J))
    z = rng.standard_normal((N, J))
    hist1 = u + sigma*rng.standard_normal((N, J))
    hist2 = s[:,None]*rho*u + np.sqrt(1-rho**2)*z + sigma*rng.standard_normal((N,J))
    stat = (hist1*hist2).sum(axis=1)
    m = np.tanh(rho*stat/(v*v-rho*rho))
    a = rho/v*m
    pred = a*y
    risk = (pred-w2)**2
    wrong = (-pred-w2)**2
    map_pred = rho/v*np.sign(stat)*y
    rows.append({
        "history_tasks":J,
        "hierarchical_bayes_MSE":float(risk.mean()),
        "SE":float(risk.std(ddof=1)/np.sqrt(N)),
        "hard_two_rule_selector_MSE":float(((map_pred-w2)**2).mean()),
        "flipped_history_MSE":float(wrong.mean()),
        "operator_sign_accuracy":float((np.sign(a)==s).mean()) if J else None
    })
    if J:
        m_counter = np.tanh(rho*(-stat)/(v*v-rho*rho))
        assert np.allclose(m_counter, -m)
        eps=1e-4
        fd=(a*(y+eps)-a*(y-eps))/(2*eps)
        assert np.max(np.abs(fd-a)) < 1e-10
        # Label-distribution-weighted prediction discrepancy equals operator error.
        random_y = np.sqrt(v)*rng.standard_normal(N)
        identity_mc = np.mean(((a-s*rho/v)*random_y)**2)
        identity_exact = v*np.mean((a-s*rho/v)**2)
        if J==8:
            identity={"monte_carlo":float(identity_mc),
                      "conditional_expectation":float(identity_exact)}
known = s*rho/v*y
out={
    "status":"CPU synthetic analytic-baseline validation; no Transformer training and no RTX 5060 timing",
    "seed":20261111,"episodes_per_setting":N,
    "rho":rho,"observation_noise_sd":sigma,
    "target_query_noise_sd":0,
    "target_only_MSE_empirical":float(np.mean(w2*w2)),
    "target_only_MSE_theory":1.,
    "known_environment_oracle_MSE_empirical":float(np.mean((known-w2)**2)),
    "known_environment_oracle_MSE_theory":float(1-rho*rho/v),
    "known_wrong_environment_MSE_empirical":float(np.mean((-known-w2)**2)),
    "known_wrong_environment_MSE_theory":float(1+3*rho*rho/v),
    "operator_risk_identity_check_J8":identity,
    "rows":rows
}
Path("analysis/oracle_sanity.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print(json.dumps(out,indent=2))

