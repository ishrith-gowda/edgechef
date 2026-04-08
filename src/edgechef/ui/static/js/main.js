/* edgechef client-side logic: sse, polling, alerts, mute */

(function () {
  "use strict";

  // dom refs
  var guidanceEl  = document.getElementById("guidance-text");
  var captionEl   = document.getElementById("caption-text");
  var frameEl     = document.getElementById("frame-count");
  var vlmEl       = document.getElementById("vlm-latency");
  var llmEl       = document.getElementById("llm-latency");
  var dotEl       = document.getElementById("status-dot");
  var muteBtn     = document.getElementById("mute-btn");
  var muteIcon    = document.getElementById("mute-icon");
  var muteStatus  = document.getElementById("mute-status");

  // alert refs
  var alertBanner = document.getElementById("alert-banner");
  var alertIcon   = document.getElementById("alert-icon");
  var alertTitle  = document.getElementById("alert-title");
  var alertMsg    = document.getElementById("alert-message");

  var _isMuted = false;

  // ---- helpers ----

  function flash(el) {
    if (!el) return;
    el.classList.remove("updating");
    void el.offsetWidth;
    el.classList.add("updating");
  }

  // ---- recipe card ----

  function updateRecipeCard(recipe) {
    if (!recipe || !recipe.name) return;
    var el = document.getElementById("recipe-info");
    if (!el) return;
    el.innerHTML =
      "<strong>" + recipe.name + "</strong><br>" +
      "Step " + recipe.current_step + " / " + recipe.total_steps + ": " +
      recipe.current_step_description;
  }

  // ---- alert management ----

  var ALERT_MAP = {
    smoke:     { icon: "\u26a0\ufe0f", title: "SMOKE DETECTED",    cls: "critical" },
    fire:      { icon: "\ud83d\udd25", title: "FIRE ALERT",         cls: "critical" },
    flame:     { icon: "\ud83d\udd25", title: "FIRE ALERT",         cls: "critical" },
    boilover:  { icon: "\u26a0\ufe0f", title: "BOILING OVER",      cls: "warning"  },
    empty_pan: { icon: "\u26a0\ufe0f", title: "UNATTENDED HEAT",   cls: "warning"  },
    burn:      { icon: "\u26a0\ufe0f", title: "FOOD BURNING",      cls: "warning"  }
  };

  window.showAlert = function (type, message) {
    var info = ALERT_MAP[type] || { icon: "\u26a0\ufe0f", title: type.toUpperCase(), cls: "warning" };
    alertBanner.className = "alert-banner " + info.cls;
    alertIcon.textContent = info.icon;
    alertTitle.textContent = info.title;
    alertMsg.textContent = message || "";
    alertBanner.classList.remove("hidden");
  };

  window.dismissAlert = function () {
    alertBanner.classList.add("hidden");
  };

  // auto-dismiss safety alerts after 10 seconds
  var _alertTimer = null;
  function showAlertTimed(type, message) {
    window.showAlert(type, message);
    clearTimeout(_alertTimer);
    _alertTimer = setTimeout(window.dismissAlert, 10000);
  }

  // ---- mute ----

  window.toggleMute = function () {
    fetch("/api/mute", { method: "POST" })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        _isMuted = d.muted;
        muteIcon.textContent = _isMuted ? "\ud83d\udd07" : "\ud83d\udd0a";
        muteBtn.classList.toggle("muted", _isMuted);
        muteStatus.textContent = _isMuted ? "Audio: OFF" : "";
      })
      .catch(function () {});
  };

  // ---- advance step ----

  window.advanceStep = function () {
    fetch("/api/advance-step", { method: "POST" })
      .then(function (r) { return r.json(); })
      .catch(function () {});
  };

  // ---- polling ----

  function pollState() {
    fetch("/api/state")
      .then(function (r) { return r.json(); })
      .then(function (d) {
        frameEl.textContent = d.frame_count;
        if (d.caption_latency_ms) vlmEl.textContent = d.caption_latency_ms;
        if (d.llm_latency_ms)     llmEl.textContent = d.llm_latency_ms;
        if (d.latest_caption && d.latest_caption !== captionEl.textContent) {
          captionEl.textContent = d.latest_caption;
        }
        if (d.recipe) updateRecipeCard(d.recipe);
        if (typeof d.is_muted !== "undefined") {
          _isMuted = d.is_muted;
          muteIcon.textContent = _isMuted ? "\ud83d\udd07" : "\ud83d\udd0a";
          muteBtn.classList.toggle("muted", _isMuted);
        }
      })
      .catch(function () {});
  }

  setInterval(pollState, 2000);
  pollState();

  // ---- sse ----

  function connectSSE() {
    var es = new EventSource("/api/events");

    es.addEventListener("guidance", function (e) {
      var d = JSON.parse(e.data);
      guidanceEl.textContent = d.text;
      flash(guidanceEl);
      llmEl.textContent = d.latency_ms.toFixed(1);
      dotEl.classList.add("live");

      // check for safety alert patterns in guidance
      var lower = d.text.toLowerCase();
      if (lower.indexOf("safety alert") !== -1) {
        if (lower.indexOf("smoke") !== -1)    showAlertTimed("smoke", d.text);
        else if (lower.indexOf("flame") !== -1 || lower.indexOf("fire") !== -1) showAlertTimed("fire", d.text);
        else if (lower.indexOf("boil") !== -1) showAlertTimed("boilover", d.text);
        else showAlertTimed("burn", d.text);
      }
    });

    es.addEventListener("recipe", function (e) {
      var d = JSON.parse(e.data);
      updateRecipeCard(d);
    });

    es.addEventListener("alert", function (e) {
      var d = JSON.parse(e.data);
      showAlertTimed(d.type, d.message);
    });

    es.addEventListener("caption", function (e) {
      var d = JSON.parse(e.data);
      captionEl.textContent = d.text;
      flash(captionEl);
      vlmEl.textContent = d.latency_ms.toFixed(1);
    });

    es.addEventListener("state", function (e) {
      var d = JSON.parse(e.data);
      if (d.latest_guidance) guidanceEl.textContent = d.latest_guidance;
      if (d.latest_caption)  captionEl.textContent  = d.latest_caption;
      dotEl.classList.add("live");
    });

    es.onerror = function () {
      dotEl.classList.remove("live");
      es.close();
      setTimeout(connectSSE, 3000);
    };
  }

  connectSSE();
})();
