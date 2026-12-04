# Spiking Reinforcement Agent [(Sra)](https://camilodoa.github.io/sra/)

Sra is a spiking neural network reinforcement learning agent that exists in your browser.
Following [Ra](https://github.com/camilodoa/ra) (Q-learning) and [Dra](https://github.com/camilodoa/dra) (deep Q-learning),
Sra navigates toward the center of the page using a **Leaky Integrate-and-Fire (LIF)** spiking neural network trained online with **Reward-Modulated Spike-Timing-Dependent Plasticity (R-STDP)** in `math.js`.


1. **Sensory encoding**: The signed `(dx, dy)` distance from Sra to the center is compressed into 4 non-negative ON/OFF receptor firing rates (`+x`, `-x`, `+y`, `-y`) using `min(1, (|d| / 220)^0.7)` and converted into Poisson spike trains over 25 simulation timesteps per decision. Far from the center, strong input rates trigger vigorous bursts; close to the center, firing tapers off naturally for finer hops.
2. **Spiking reservoir**: A sparse excitatory/inhibitory hidden layer (`4 -> 20`) integrates input spikes and emits binary spikes whenever a neuron's membrane potential crosses `vTh`.
3. **Motor readout & exploration**: 4 plastic motor LIF neurons (`Down`, `Right`, `Up`, `Left`) accumulate spikes with small stochastic membrane noise for spike-driven exploration; the winning neuron's spike count sets both the movement direction and the snappy burst speed/cadence.
4. **R-STDP learning**: Pre- and post-synaptic traces build an STDP eligibility trace across each decision window, which is modulated by Sra's normalized distance progress toward the center.

Here are the current parameters:

```javascript
this.snnParams = {
  numInputs: 4,
  numHidden: 20,
  numOutputs: 4,
  timesteps: 25,
  beta: 0.7,
  vTh: 1.0,
  tauTrace: 0.75,
  alpha: 0.14,
  noiseStd: 0.22,
  wMin: 0.02,
  wMax: 0.45
};
```

When you open the page, Sra starts updating its synaptic weights from experience. When you close the page, it forgets.

Made with `paper.js` and `math.js`.
Inspired by [otoro.net](https://otoro.net/).
