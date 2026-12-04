/*
spiking reinforcement learning in the browser

dependencies:
paper.js
math.js
snn.js
*/
paper.install(window);
window.onload = function() {
  /*
  universe
   */
  // take space
  paper.setup('space');
  // number of babies
  const n = 1;
  // color
  const bodyColor = '#bfb4ff';
  // goal
  var goal = new Point(view.center.x, view.center.y);
  // max world's inertia (normalized relative to unit action vector)
  const inertia = 0.45;
  // goal's size
  var heavenSize = 20;
  /*
  symbols
   */
  // head
  const head = new Path.Oval([0, 0], [40, 53]);
  head.fillColor = bodyColor;
  head.strokeColor = null;
  const headSym = new Symbol(head);
  // arms
  const rightArm = new Path.Oval([0, 0], [30, 5]);
  rightArm.fillColor = bodyColor;
  rightArm.strokeColor = null;
  rightArm.rotate(315);
  const rightArmSym = new Symbol(rightArm);
  const leftArm = new Path.Oval([0, 0], [30, 5]);
  leftArm.fillColor = bodyColor;
  leftArm.strokeColor = null;
  leftArm.rotate(225);
  const leftArmSym = new Symbol(leftArm);
  // legs
  const rightLeg = new Path.Oval([0, 0], [30, 5]);
  rightLeg.fillColor = bodyColor;
  rightLeg.strokeColor = null;
  rightLeg.rotate(300);
  const rightLegSym = new Symbol(rightLeg);
  const leftLeg = new Path.Oval([0, 0], [30, 5]);
  leftLeg.fillColor = bodyColor;
  leftLeg.strokeColor = null;
  leftLeg.rotate(240);
  const leftLegSym = new Symbol(leftLeg);
  // eye
  const eye = new Path.Oval([0, 0], [20, 11]);
  eye.fillColor = 'white';
  eye.strokeColor = null;
  eye.strokeWidth = 0.5;
  const eyeSym = new Symbol(eye);
  // eyelid
  const eyeLid = new Path.Oval([0, 0], [20, 11]);
  eyeLid.fillColor = null;
  eyeLid.strokeColor = null;
  const eyeLidSym = new Symbol(eyeLid);
  // iris
  const iris = new Path.Oval([0, 0], [9, 9]);
  iris.fillColor = '#77b5fe';
  iris.strokeColor = null;
  const irisSym = new Symbol(iris);
  // pupil
  const pupil = new Path.Oval([0, 0], [5, 5]);
  pupil.fillColor = 'black';
  pupil.strokeColor = null;
  const pupilSym = new Symbol(pupil);
  // eye shine
  const shine = new Path.Oval([0, 0], [1.5, 1.5]);
  shine.fillColor = 'white';
  shine.strokeColor = null;
  const shineSym = new Symbol(shine);
  // heaven
  const heaven = new Path.Oval(goal, [heavenSize, heavenSize]);
  heaven.fillColor = '#ffeac3';
  heaven.strokeColor = null;
  const heavenSym = new Symbol(heaven);

  const innergate = new Path.Oval(goal, [2 * heavenSize, 2 * heavenSize]);
  innergate.fillColor = null;
  innergate.strokeColor = '#f9ead0';
  innergate.strokeWidth = 2;
  const innergateSym = new Symbol(innergate);

  const outergate = new Path.Oval(goal, [4 * heavenSize, 4 * heavenSize]);
  outergate.fillColor = null;
  outergate.strokeColor = '#f5fafa';
  outergate.strokeWidth = 1;
  const outergateSym = new Symbol(outergate);
  /*
  Objects
   */
  const CovetedLocation = Base.extend({
    /*
    Coveted Location
     */
    initialize: function () {
      /*
      initialize class
       */
      this.heaven = heavenSym.place();
      this.innergate = innergateSym.place();
      this.outergate = outergateSym.place();
    },
    update: function (position) {
      this.heaven.matrix = new Matrix().translate(position);
      this.innergate.matrix = new Matrix().translate(position);
      this.outergate.matrix = new Matrix().translate(position);
    }
  });
  const Sra = Base.extend({
    /*
    Sra
     */
    initialize: function (position) {
      /*
      initialize class
       */
      // initial position and velocity
      this.vel = Point.random();
      this.loc = position;
      while (Math.abs(view.center.x - this.loc.x) <= heavenSize * 4 &&
        Math.abs(view.center.y - this.loc.y) <= heavenSize * 4) {
        this.loc = Point.random().multiply(view.size);
      }
      this.ability = 45;
      // action time length
      this.actionCount = this.ability + gaussianSample() * 2;
      // spike-modulated speed range
      this.baseSpeed = 1.4;
      this.maxSpeed = 6.5;
      this.lastBurstStrength = 0.5;
      // body
      this.rightarm = rightArmSym.place();
      this.leftarm = leftArmSym.place();
      this.rightleg = rightLegSym.place();
      this.leftleg = leftLegSym.place();
      this.head = headSym.place();
      // eye
      this.eye = eyeSym.place();
      this.iris = irisSym.place();
      this.pupil = pupilSym.place();
      this.shine = shineSym.place();
      this.eyelid = eyeLidSym.place();
      // movement
      this.blinking = false;
      this.blinkCounter = 0;
      this.movementCounter = 0;
      this.blinkLength = 50;
      // actions available (Down, Right, Up, Left)
      this.actions = [
        this.goDown,
        this.goRight,
        this.goUp,
        this.goLeft
      ];
      // spiking neural network
      this.snnParams = {
        numInputs: 4,
        numHidden: 20,
        numOutputs: this.actions.length,
        timesteps: 25,
        beta: 0.7,
        vTh: 1.0,
        tauTrace: 0.75,
        alpha: 0.14,
        noiseStd: 0.22,
        wMin: 0.02,
        wMax: 0.45
      };
      this.network = new snn(this.snnParams);
      this.decisionCount = 0;
      this.prevDist = null;
      this.prevLoc = null;
      this.prevActionIdx = null;
    },
    /*
    spiking neural network
     */
    getSensoryRates: function () {
      /*
      encode signed (dx, dy) distance to goal into 4 distance-proportional ON/OFF rates:
      far offsets drive strong firing (~1.0); near offsets taper down so hops get finer
       */
      const delta = goal.subtract(this.loc);
      const rx = Math.min(1, Math.pow(Math.abs(delta.x) / 220, 0.7));
      const ry = Math.min(1, Math.pow(Math.abs(delta.y) / 220, 0.7));
      return [
        delta.x > 0 ? rx : 0,
        delta.x < 0 ? rx : 0,
        delta.y > 0 ? ry : 0,
        delta.y < 0 ? ry : 0
      ];
    },
    /*
    behavioral animations
     */
    blink: function () {
      /*
      blink sometimes
       */
      if (this.blinking && this.blinkCounter > this.blinkLength) {
        // If the lunar baby is blinking, stop it from blinking
        this.eyelid.symbol.item.fillColor = null;
        this.blinking = false;
        this.blinkCounter = 0; // reset blink counter
      }
      // If the baby is not blinking, it has a chance to blink
      else if (!this.blinking && Math.random() < 0.001) {
        this.eyelid.symbol.item.fillColor = bodyColor;
        this.blinking = true;
        this.blinkCounter = 0;
      } else if (this.blinking) {
        this.blinkCounter += 1;
      }
    },
    wave: function () {
      /*
      todo this wave animation that also depends on movement
       */
    },
    /*
    symbol position
     */
    renderChanges: function () {
      /*
      update position of symbols to match current loc
       */
      this.head.matrix = new Matrix().translate(this.loc);
      this.eye.matrix = new Matrix().translate(this.loc);
      this.iris.matrix = new Matrix().translate(this.loc);
      this.pupil.matrix = new Matrix().translate(this.loc);
      this.eyelid.matrix = new Matrix().translate(this.loc);
      // arms and their offset to loc
      const rightArmLoc = Object.assign({}, this.loc);
      rightArmLoc.x -= 15;
      this.rightarm.matrix = new Matrix().translate(rightArmLoc);
      const leftArmLoc = Object.assign({}, this.loc);
      leftArmLoc.x += 15;
      this.leftarm.matrix = new Matrix().translate(leftArmLoc);
      // legs and their offset
      const rightLegLoc = Object.assign({}, this.loc);
      rightLegLoc.x -= 6;
      rightLegLoc.y += 15;
      this.rightleg.matrix = new Matrix().translate(rightLegLoc);
      const leftLegLoc = Object.assign({}, this.loc);
      leftLegLoc.x += 6;
      leftLegLoc.y += 15;
      this.leftleg.matrix = new Matrix().translate(leftLegLoc);
      // eye shine and its offset
      const shineLoc = Object.assign({}, this.loc);
      shineLoc.x += 1;
      shineLoc.y -= 1;
      this.shine.matrix = new Matrix().translate(shineLoc);
    },
    /*
    actions
     */
    rewardPreviousStep: function () {
      /*
      compute scale-invariant distance progress in [-1, 1] and update R-STDP weights
       */
      if (this.prevDist === null || this.prevLoc === null || this.prevActionIdx === null) {
        return;
      }
      const distNow = goal.subtract(this.loc).length;
      const movedDist = Math.max(12, this.loc.subtract(this.prevLoc).length);
      const reward = Math.max(-1, Math.min(1, (this.prevDist - distNow) / movedDist));
      this.network.learn(reward, this.prevActionIdx);
    },
    chooseAction: function () {
      /*
      rewards the previous spiking decision based on distance progress,
      then simulates the SNN to choose the next motor action and burst intensity
       */
      this.rewardPreviousStep();

      const noiseScale = Math.max(0.25, Math.exp(-this.decisionCount / 120));
      const { action, counts } = this.network.forward(this.getSensoryRates(), noiseScale);

      // Scale burst strength by how strongly the winning motor neuron fired
      this.lastBurstStrength = counts[action] / this.snnParams.timesteps;
      this.prevDist = goal.subtract(this.loc).length;
      this.prevLoc = this.loc.clone();
      this.prevActionIdx = action;
      this.decisionCount += 1;

      return this.actions[action];
    },
    goDown: function (position, velocity) {
      /*
      returns vector pointing downward
       */
      return redirect(position, velocity, 90);
    },
    goUp: function (position, velocity) {
      /*
      returns vector pointing upward
       */
      return redirect(position, velocity, 270);
    },
    goLeft: function (position, velocity) {
      /*
      returns vector pointing left
       */
      return redirect(position, velocity, 180);
    },
    goRight: function (position, velocity) {
      /*
      returns vector pointing right
       */
      return redirect(position, velocity, 0);
    },
    /*
    movement
     */
    float: function () {
      /*
      lunge with an exponentially decaying burst impulse from the latest spike output
       */
      const progress = Math.min(1, this.movementCounter / Math.max(1, this.actionCount));
      const impulse = spikeImpulse(progress);
      var dx = impulse * this.vel.x,
          dy = impulse * this.vel.y,
          x = this.loc.x += dx,
          y = this.loc.y += dy;
      // bounce off the walls.
      if (x < 0 || x > view.size.width) {
        this.vel.x *= -1;
        this.loc.x = Math.max(0, Math.min(view.size.width, this.loc.x));
      }
      if (y < 0 || y > view.size.height) {
        this.vel.y *= -1;
        this.loc.y = Math.max(0, Math.min(view.size.height, this.loc.y));
      }
      // expelled from the gates
      if (Math.pow(x - goal.x, 2) + Math.pow(y - goal.y, 2) < Math.pow(2.2 * heavenSize, 2)) {
        // Reward the action that reached the center before teleporting
        this.rewardPreviousStep();
        this.loc = Point.random().multiply(view.size);
        this.prevDist = null;
        this.prevLoc = null;
        this.prevActionIdx = null;
      }
      // this is a bug
      delete this.vel._angle;
    },
    step: function () {
      /*
      experience the world in a time step
       */
      if (this.movementCounter >= this.actionCount) {
        // when the previous action expires perform a new one
        this.movementCounter = 0;
        // think
        this.vel = this.chooseAction()(this.loc, this.vel);
        // scale burst speed directly by motor neuron spike intensity
        // (distance-coded inputs naturally produce slower, finer hops near the center)
        this.vel.length = this.baseSpeed + (this.maxSpeed - this.baseSpeed) * this.lastBurstStrength;
        this.actionCount = Math.max(20, this.ability * (1.15 - 0.45 * this.lastBurstStrength) + gaussianSample() * 2);
      } else {
        // otherwise continue moving
        this.float();
        this.movementCounter += 1;
      }
      this.blink();
      this.renderChanges();
    }
  });
  /*
  Utility functions
   */
  var redirect = (position, velocity, degrees) => {
    /*
    changes velocity according to the degree of movement and normalized inertia
     */
    const prevDir = velocity.length > 0 ? velocity.normalize(inertia) : new Point(0, 0);
    return new Point(Math.cos(toRadian(degrees)), Math.sin(toRadian(degrees))).add(prevDir);
  };
  var toRadian = (angle) => {
    /*
    translates degrees to radian
     */
    return (angle * Math.PI / 180);
  };
  var gaussianSample = () => {
    /*
    returns random number sampled from a gaussian from ~ -3 to 3
     */
    var u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  };
  var spikeImpulse = (x) => {
    /*
    snappy burst curve: peaks immediately at x=0 and decays exponentially
     */
    return Math.exp(-3.5 * x) + 0.1;
  };
  /*
  exist / main
   */
  // create babies
  const lunarBabies = [];
  for (var i = 0; i < n; i++) {
    lunarBabies.push(new Sra(Point.random().multiply(view.size)));
  }
  // make coveted goal
  const ideal = new CovetedLocation();
  ideal.update(goal);

  /*
  register effects
   */
  view.onFrame = function () {
    /*
    every frame we update the world
     */
    for (var i = 0, l = lunarBabies.length; i < l; i++) {
      lunarBabies[i].step();
    }
  };
};
