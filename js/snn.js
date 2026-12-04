/*
spiking neural network (Leaky Integrate-and-Fire + Reward-Modulated STDP)
dependencies:
math.js
*/

var snn = class {
    constructor({
        numInputs = 4,
        numHidden = 20,
        numOutputs = 4,
        timesteps = 25,
        beta = 0.7,
        vTh = 1.0,
        tauTrace = 0.75,
        alpha = 0.14,
        noiseStd = 0.22,
        wMin = 0.02,
        wMax = 0.45
    } = {}) {
        /*
        Input shape: 4 ON/OFF directional receptor firing rates in [0, 1]
        Hidden layer: sparse excitatory/inhibitory LIF reservoir
        Output layer: 4 plastic motor LIF neurons (Down, Right, Up, Left)
        */
        this.numInputs = numInputs;
        this.numHidden = numHidden;
        this.numOutputs = numOutputs;
        this.timesteps = timesteps;
        this.beta = beta;
        this.vTh = vTh;
        this.tauTrace = tauTrace;
        this.alpha = alpha;
        this.noiseStd = noiseStd;
        this.wMin = wMin;
        this.wMax = wMax;

        // Balanced direction-tuned E/I reservoir: each sensory channel drives an equal
        // hidden subpopulation and inhibits orthogonal channels so axes stay decoupled
        this.w1 = math.map(math.zeros(this.numInputs, this.numHidden), (v, idx) => {
            const [inp, hid] = idx;
            if (inp === hid % this.numInputs) {
                return 0.7 + Math.random() * 0.3;
            }
            return -0.4;
        });

        // Plastic readout weights initialized in an unsaturated regime (0..18 spikes / 25)
        this.w2 = math.map(math.zeros(this.numHidden, this.numOutputs), function() {
            return 0.10 + Math.random() * 0.05;
        });

        // Normalized STDP eligibility trace for readout synapses
        this.e2 = math.zeros(this.numHidden, this.numOutputs);
        this.avgReward = 0;
    }

    forward(rates, noiseScale = 1.0) {
        // Simulate LIF dynamics across `this.timesteps` discrete steps
        let v1 = math.zeros(1, this.numHidden);
        let v2 = math.zeros(1, this.numOutputs);
        let x1 = math.zeros(1, this.numHidden);
        let x2 = math.zeros(1, this.numOutputs);
        let e2 = math.zeros(this.numHidden, this.numOutputs);

        const outCounts = new Array(this.numOutputs).fill(0);
        const r = math.reshape(math.matrix(rates), [1, this.numInputs]);

        for (let t = 0; t < this.timesteps; t++) {
            // Rate-code sensory inputs into Poisson spike trains
            const s0 = math.map(r, rate => (Math.random() < rate ? 1 : 0));

            // Hidden LIF layer
            const i1 = math.multiply(s0, this.w1);
            v1 = math.add(math.multiply(this.beta, v1), i1);
            const s1 = math.map(v1, v => (v >= this.vTh ? 1 : 0));
            v1 = math.subtract(v1, math.multiply(this.vTh, s1));

            // Motor LIF layer with stochastic membrane noise and soft lateral inhibition
            const noise = math.map(math.zeros(1, this.numOutputs), () =>
                (Math.random() - 0.3) * this.noiseStd * noiseScale
            );
            const i2 = math.add(math.multiply(s1, this.w2), noise);
            v2 = math.add(math.multiply(this.beta, v2), i2);
            const s2 = math.map(v2, v => (v >= this.vTh ? 1 : 0));

            const spikes = s2.toArray()[0];
            let anyFired = false;
            for (let k = 0; k < this.numOutputs; k++) {
                if (spikes[k] > 0) {
                    outCounts[k] += 1;
                    anyFired = true;
                }
            }
            if (anyFired) {
                v2 = math.map(v2, (v, idx) => (spikes[idx[1]] > 0 ? v - this.vTh : v * 0.65));
            }

            // Pre- and post-synaptic traces + STDP eligibility (LTP - LTD)
            x1 = math.add(math.multiply(this.tauTrace, x1), s1);
            x2 = math.add(math.multiply(this.tauTrace, x2), s2);
            const ltp = math.multiply(math.transpose(x1), s2);
            const ltd = math.multiply(math.transpose(s1), x2);
            e2 = math.add(e2, math.subtract(ltp, math.multiply(0.3, ltd)));
        }

        this.e2 = math.multiply(1 / this.timesteps, e2);

        // Select motor neuron with the highest spike count (random tie-break)
        let maxCount = -1;
        let best = [];
        for (let k = 0; k < this.numOutputs; k++) {
            if (outCounts[k] > maxCount) {
                maxCount = outCounts[k];
                best = [k];
            } else if (outCounts[k] === maxCount) {
                best.push(k);
            }
        }

        return {
            action: best[Math.floor(Math.random() * best.length)],
            counts: outCounts
        };
    }

    learn(reward, chosenAction) {
        // Three-factor R-STDP: modulate only the chosen motor action's synapses
        const actionMask = math.zeros(this.numHidden, this.numOutputs);
        for (let h = 0; h < this.numHidden; h++) {
            actionMask.set([h, chosenAction], 1);
        }

        const gatedElig = math.dotMultiply(this.e2, actionMask);
        const deltaW = math.multiply(this.alpha * reward, gatedElig);
        // Mild homeostatic pull keeps unused motor pathways from going silent
        const homeo = math.multiply(0.008, math.subtract(0.12, this.w2));

        this.w2 = math.map(math.add(this.w2, math.add(deltaW, homeo)), w =>
            Math.max(this.wMin, Math.min(this.wMax, w))
        );
        this.avgReward = 0.9 * this.avgReward + 0.1 * reward;
    }
};

if (typeof module !== 'undefined' && module.exports) {
    module.exports = snn;
}
