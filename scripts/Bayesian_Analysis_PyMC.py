# %%
import numpy as np
import pandas as pd
import xarray as xr
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# %%

# %% [markdown]
# # Estimating Normal Parameters Across Iris Subgroups

# %%
iris = load_iris()
(iris.feature_names, iris.target_names)

# %%
obs_raw = iris.data[:, 0] # sepal length
obs_mean = obs_raw.mean()
obs_std = obs_raw.std()
obs_z = (obs_raw - obs_mean) / obs_std  # standardized z-scores

# %%
species_idx = iris.target
species_names = iris.target_names
coords = {'species': species_names}

# %%
with pm.Model(coords=coords) as model:

    # Prior distributions
    mu_z = pm.Normal('mu_z', mu=0.0, sigma=1.0, dims='species')
    sigma_z = pm.HalfNormal('sigma_z', sigma=1.0, dims='species')

    # Likelihood connecting priors to observed data
    y = pm.Normal(
        'y', mu=mu_z[species_idx], sigma=sigma_z[species_idx], observed=obs_z
    )

    # Transform back from z-scores to the original scale
    mu = pm.Deterministic('mu', mu_z * obs_std + obs_mean, dims='species')
    sigma = pm.Deterministic('sigma', sigma_z * obs_std, dims='species')

    # Sample from the posterior distribution
    idata = pm.sample(
        draws=1_000, tune=1_000, chains=4, random_seed=42
    )

# %%
print(az.summary(idata, var_names=['mu', 'sigma']))

# %%
az.plot_trace_dist(idata, var_names=['mu', 'sigma'], compact=True, figure_kwargs={'layout': 'constrained'}).add_legend(['species', '__variable__'])

# %%
az.plot_dist(idata, var_names=['mu', 'sigma'], figure_kwargs={'layout': 'constrained'})

# %%
az.plot_forest(idata, var_names=['mu', 'sigma'], combined=True, figure_kwargs={'layout': 'constrained'})

# %%

# %% [markdown]
# # Simple Linear Regression: Flipper Length vs. Body Mass

# %%
penguins = sns.load_dataset("penguins").dropna(
    subset=["flipper_length_mm", "body_mass_g"]
)
penguins.head()

# %%
obs_x_raw = penguins["flipper_length_mm"].values
obs_y_raw = penguins["body_mass_g"].values

obs_x_mean, obs_x_std = obs_x_raw.mean(), obs_x_raw.std()
obs_y_mean, obs_y_std = obs_y_raw.mean(), obs_y_raw.std()

obs_x_z = (obs_x_raw - obs_x_mean) / obs_x_std
obs_y_z = (obs_y_raw - obs_y_mean) / obs_y_std

# %%
with pm.Model() as model:
    
    # Prior distributions
    intercept_z = pm.Normal('intercept_z', mu=0.0, sigma=1.0)
    slope_z = pm.Normal('slope_z', mu=0.0, sigma=1.0)
    sigma_z = pm.HalfNormal('sigma_z', sigma=1.0)

    # Linear predictor and likelihood
    mu_z = intercept_z + slope_z * obs_x_z
    y = pm.Normal('y', mu=mu_z, sigma=sigma_z, observed=obs_y_z)

    # Transform back from z-scores to the original scale
    slope = pm.Deterministic('slope', slope_z * (obs_y_std / obs_x_std))
    intercept = pm.Deterministic('intercept', obs_y_mean + intercept_z * obs_y_std - slope * obs_x_mean)
    sigma = pm.Deterministic('sigma', sigma_z * obs_y_std)

    # Sample posterior
    idata = pm.sample(draws=1_000, tune=1_000, chains=4, random_seed=42)

# %%
print(az.summary(idata, var_names=['intercept', 'slope']))

# %%
az.plot_trace_dist(idata, var_names=['intercept', 'slope'], compact=True, figure_kwargs={'layout': 'constrained'}).add_legend(['__variable__'])

# %%
az.plot_dist(idata, var_names=['intercept', 'slope'], figure_kwargs={'layout': 'constrained'})

# %%
az.plot_forest(idata, var_names=['intercept', 'slope'], combined=True, figure_kwargs={'layout': 'constrained'})

# %%
# Plot the posterior regression fit, credible & predictive intervals

# Create the x-grid and compute posterior lines
post = idata.posterior
x_grid_xr = xr.DataArray(
    np.linspace(obs_x_raw.min(), obs_x_raw.max(), 100), dims=['x']
)
mu_pred_xr = post['intercept'] + post['slope'] * x_grid_xr

# Simulate posterior predictive observations (mu + normal noise sigma)
rng = np.random.default_rng(42)
y_pred_vals = rng.normal(
    loc=mu_pred_xr.values,
    scale=post['sigma'].values[..., None],
)
y_pred_xr = xr.DataArray(y_pred_vals, dims=['chain', 'draw', 'x'])

# Compute 94% HDIs for both the mean (credible) and observations (predictive)
ci_hdi = mu_pred_xr.azstats.hdi(dim=['chain', 'draw'], prob=0.94)
pi_hdi = y_pred_xr.azstats.hdi(dim=['chain', 'draw'], prob=0.94)

# Plot everything together 
fig, ax = plt.subplots(figsize=(8, 5))

ax.fill_between(
    x_grid_xr,
    pi_hdi.sel(ci_bound='lower'),
    pi_hdi.sel(ci_bound='upper'),
    color='crimson',
    alpha=0.12,
    label='94% Predictive Interval',
)

ax.fill_between(
    x_grid_xr,
    ci_hdi.sel(ci_bound='lower'),
    ci_hdi.sel(ci_bound='upper'),
    color='crimson',
    alpha=0.30,
    label='94% Credible Interval',
)

ax.scatter(
    obs_x_raw, obs_y_raw, color='steelblue', alpha=0.6, label='Observed data'
)

ax.plot(
    x_grid_xr,
    mu_pred_xr.mean(dim=['chain', 'draw']),
    color='crimson',
    lw=2,
    label='Posterior mean',
)

ax.set_xlabel('Flipper Length (mm)')
ax.set_ylabel('Body Mass (g)')
ax.set_title('Bayesian Linear Regression: Flipper Length vs. Body Mass')
ax.legend()
plt.show()

# %%

# %% [markdown]
# # A/B Testing: Titanic Survival (2nd vs. 3rd Class)

# %%
titanic = sns.load_dataset('titanic')
ab_df = titanic[titanic['pclass'].isin([2, 3])]
ab_df.head()

# %%
summary_df = (
    ab_df.groupby('class', observed=True)['survived']
    .agg(n_total='count', n_survived='sum')
    .loc[['Third', 'Second']]
)
summary_df

# %%
coords = {'group': ['Third', 'Second']}
idx_third = coords['group'].index('Third')
idx_second = coords['group'].index('Second')

# %%
with pm.Model(coords=coords) as model:

    # Prior distributions
    p = pm.Beta('p', alpha=1.0, beta=1.0, dims='group')

    # Likelihood
    y = pm.Binomial(
        'y',
        n=summary_df['n_total'].values,
        p=p,
        observed=summary_df['n_survived'].values,
        dims='group',
    )

    # A/B test metrics
    p_third = p[idx_third]
    p_second = p[idx_second]
    diff = pm.Deterministic('diff', p_second - p_third)
    rel_lift = pm.Deterministic('rel_lift', (p_second - p_third) / p_third)

    # Sample posterior
    idata = pm.sample(draws=1_000, tune=1_000, chains=4, random_seed=42)

# %%
print(az.summary(idata, var_names=['p', 'diff', 'rel_lift']))

# %%
prob_b_beats_a = (idata.posterior["diff"] > 0).mean().item()
print(f"P(Second > Third): {prob_b_beats_a:.1%}")

# %%
az.plot_trace_dist(idata, var_names=['p', 'diff', 'rel_lift'], compact=True, figure_kwargs={'layout': 'constrained'}).add_legend(['group', '__variable__'])

# %%
az.plot_dist(idata, var_names=['p', 'diff', 'rel_lift'], figure_kwargs={'layout': 'constrained'})

# %%
az.plot_forest(idata, var_names=['p', 'diff', 'rel_lift'], combined=True, figure_kwargs={'layout': 'constrained'})
