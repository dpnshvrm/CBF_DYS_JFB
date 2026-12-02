Promising Computational Gains, with Limitations in Theoretical Coverage and Experimental Evaluation
Official Reviewby Program Committee EuaX08 Oct 2026, 03:26 (modified: 24 Oct 2026, 08:19)Program Chairs, Area Chairs, Senior Program Committee, Program Committee EuaX, Authors, Program Committee SubmittedRevisions
Paper Summary:
This paper studies end-to-end learning of feedback control policies with control barrier function (CBF) safety layers. It combines Davis–Yin splitting (DYS) for solving the safety-layer quadratic programs with Jacobian-free backpropagation (JFB) to reduce training time and memory costs. The paper provides descent and gradient-flow convergence analyses and evaluates the method on single-integrator, double-integrator, and quadcopter tasks, with the largest example involving 1,200 state dimensions and 400 control inputs.

#### **Review**

**Official Review**by Program Committee ELP6**22 Oct 2026, 04:18 (modified: 24 Oct 2026, 08:19)**Program Chairs, Area Chairs, Senior Program Committee, Program Committee ELP6, Authors, Program Committee Submitted[Revisions](https://openreview.net/revisions?id=yMLTzMZ3Io)

 **Paper Summary:** The paper proposes a method for learning high-dimensional feedback controllers under hard constraints by integrating control barrier functions into a neural network. This is done by embedding a quadratic program as an optimization layer within the network. The method is made to work with high dimensions by building off recent jacobian-free backpropagation work and shows this results in solutions in up to 1200 dimensional state problems while using fewer cpu and gpu memory than existing methods.

 **Strengths:** * The challenge of introducing hard constraints into a neural policy is an interesting one, and the proposed solution appears to be an effective solution to this.

* The results are fairly convincing, producing solutions across multiple types of dynamical systems with strong cpu/gpu reductions.

 **Weaknesses:** * The theoretical novelty is somewhat incremental, directly building off prior of DYS and JFB works and largely extends prior proofs (even the format of them).

* There is no non-end-to-end policy as a point of comparison, e.g. train a policy independently and then apply CBF-QF at deployment. This would help to justify the utility of end-to-end optimization.
* The experiments don't analyze the quality of the produced plans at all (just their existence and cpu/gpu memory).
* Some of the assumptions seem rather strong (particularly Assumptions 7 and 8 which are stronger than normal). For example assumption 7 says the variance must be 0 when the hamiltonian gradient is 0. This may not hold on relatively simple cases (e.g. a robots that go left/right around an obstacle). Similarly, assumption 8 would fail any time a time average is much smaller than a peak average (e.g. opposite inputs). These aren't necessarily huge problems, but they do restrict what problems the convergence analysis holds on.

 **Justification of Recommendation:** While I list more weaknesses than strengths, in general the weaknesses are relatively minor. My biggest issue is with the lack of a non-end-to-end baseline and that the experiments don't analyze plan quality at all. This means I can't give this paper more than a borderline score.

 **Specific Points of Feedback for Rebuttal:** Are the assumptions as restrictive as they appear to be? See my last weakness point above.

**Rating:** **6: Marginally above acceptance threshold**

**Confidence:** **2: The reviewer is willing to defend the evaluation, but it is quite likely that the reviewer did not understand central parts of the paper**

#### **Promising Computational Gains, with Limitations in Theoretical Coverage and Experimental Evaluation**

**Official Review**by Program Committee EuaX**08 Oct 2026, 03:26 (modified: 24 Oct 2026, 08:19)**Program Chairs, Area Chairs, Senior Program Committee, Program Committee EuaX, Authors, Program Committee Submitted[Revisions](https://openreview.net/revisions?id=ingvI3e0B0)

 **Paper Summary:** This paper studies end-to-end learning of feedback control policies with control barrier function (CBF) safety layers. It combines Davis–Yin splitting (DYS) for solving the safety-layer quadratic programs with Jacobian-free backpropagation (JFB) to reduce training time and memory costs. The paper provides descent and gradient-flow convergence analyses and evaluates the method on single-integrator, double-integrator, and quadcopter tasks, with the largest example involving 1,200 state dimensions and 400 control inputs.

 **Strengths:** 1.Differentiating through safety layers at every time step creates a substantial training cost. Combining DYS with JFB avoids retaining the computation graph of all solver iterations and offers a relatively straightforward approach to reducing this cost.

2.The DYS-AD baseline uses the same forward solver, helping isolate the benefits of approximate backpropagation. Table 2 shows reduced GPU memory usage relative to DYS-AD. The proposed method also completes training on the 100-quadcopter example, where the other baselines fail, demonstrating a useful scaling advantage in the reported experiments.

3.The theoretical analysis considers both the nonsmooth safety layer and the gradient approximation introduced by JFB. Establishing descent and convergence results for the trajectory-level training objective goes beyond analyzing an individual optimization layer and is a valuable part of the work.

 **Weaknesses:** 1.Assumption 3 requires the constraint matrix to have full row rank, but both double-integrator examples have more constraints than control inputs and cannot satisfy this condition. Consequently, the contraction and training convergence results relying on this assumption do not cover these experimental settings.

2.The high-dimensional examples are constructed mainly by increasing the number of agents, without demonstrating constraints that couple different agents. Given the network output, the safety-layer QP can be decomposed across agents, but it is unclear whether the baselines exploit this structure. Scalability on high-dimensional tasks with coupled constraints remains untested.

3.The methods achieve different final control costs in Table 1, with some baselines obtaining lower costs than DYS-JFB. The paper does not compare the total training time required to reach comparable control performance, limiting the assessment of practical training efficiency. The extent to which the relaxed baseline violates the original CBF constraints is also not reported.

 **Justification of Recommendation:** I lean toward acceptance. The paper offers a relatively straightforward approach to a meaningful computational bottleneck in safe control policy learning. The DYS-AD comparison demonstrates computational benefits from approximate backpropagation, and the 100-quadcopter result shows a scaling advantage over the evaluated baselines. My main reservations concern the theoretical assumptions not covering some experiments, whether the baselines exploit the structure of the high-dimensional tasks, and the lack of efficiency comparisons at comparable control performance. These issues prevent a stronger recommendation, but the method and reported results still support a weak accept.

 **Specific Points of Feedback for Rebuttal:** 1.Does Assumption 3 require the full constraint matrix to have full row rank? How should the theoretical guarantees be interpreted for the two double-integrator examples that do not satisfy this condition?

2.Do the multi-agent examples include constraints coupling different agents? Do the baselines exploit the agent-wise separability of the safety-layer QP?

3.Are results available comparing the total training time needed to reach comparable control performance? What is the actual violation of the original CBF constraints under the relaxed baseline?

**Rating:** **6: Marginally above acceptance threshold**

**Confidence:** **4: The reviewer is confident but not absolutely certain that the evaluation is correct**

Strengths:
1.Differentiating through safety layers at every time step creates a substantial training cost. Combining DYS with JFB avoids retaining the computation graph of all solver iterations and offers a relatively straightforward approach to reducing this cost.

2.The DYS-AD baseline uses the same forward solver, helping isolate the benefits of approximate backpropagation. Table 2 shows reduced GPU memory usage relative to DYS-AD. The proposed method also completes training on the 100-quadcopter example, where the other baselines fail, demonstrating a useful scaling advantage in the reported experiments.

3.The theoretical analysis considers both the nonsmooth safety layer and the gradient approximation introduced by JFB. Establishing descent and convergence results for the trajectory-level training objective goes beyond analyzing an individual optimization layer and is a valuable part of the work.

Weaknesses:
1.Assumption 3 requires the constraint matrix to have full row rank, but both double-integrator examples have more constraints than control inputs and cannot satisfy this condition. Consequently, the contraction and training convergence results relying on this assumption do not cover these experimental settings.

2.The high-dimensional examples are constructed mainly by increasing the number of agents, without demonstrating constraints that couple different agents. Given the network output, the safety-layer QP can be decomposed across agents, but it is unclear whether the baselines exploit this structure. Scalability on high-dimensional tasks with coupled constraints remains untested.

3.The methods achieve different final control costs in Table 1, with some baselines obtaining lower costs than DYS-JFB. The paper does not compare the total training time required to reach comparable control performance, limiting the assessment of practical training efficiency. The extent to which the relaxed baseline violates the original CBF constraints is also not reported.

Justification of Recommendation:
I lean toward acceptance. The paper offers a relatively straightforward approach to a meaningful computational bottleneck in safe control policy learning. The DYS-AD comparison demonstrates computational benefits from approximate backpropagation, and the 100-quadcopter result shows a scaling advantage over the evaluated baselines. My main reservations concern the theoretical assumptions not covering some experiments, whether the baselines exploit the structure of the high-dimensional tasks, and the lack of efficiency comparisons at comparable control performance. These issues prevent a stronger recommendation, but the method and reported results still support a weak accept.

Specific Points of Feedback for Rebuttal:
1.Does Assumption 3 require the full constraint matrix to have full row rank? How should the theoretical guarantees be interpreted for the two double-integrator examples that do not satisfy this condition?

2.Do the multi-agent examples include constraints coupling different agents? Do the baselines exploit the agent-wise separability of the safety-layer QP?

3.Are results available comparing the total training time needed to reach comparable control performance? What is the actual violation of the original CBF constraints under the relaxed baseline?

Rating: 6: Marginally above acceptance threshold
Confidence: 4: The reviewer is confident but not absolutely certain that the evaluation is correct


#### **Paper addresses an important problem, but lacks in key areas**

**Official Review**by Program Committee 4Ksj**30 Aug 2026, 20:25 (modified: 24 Oct 2026, 08:19)**Program Chairs, Area Chairs, Senior Program Committee, Program Committee 4Ksj, Authors, Program Committee Submitted[Revisions](https://openreview.net/revisions?id=ziHUdcsbir)

 **Paper Summary:** This paper presents an approach to end-to-end learning of safe control based on the CBF-QP formulation using Davis–Yin Splitting and Jacobian-Free Backpropagation to address the computational bottlenecks that prevent its application to high-dimensional systems. Convergence analysis and proofs are presented, followed by numerical experiments on common control benchmarks and some high-dimensional systems, showing that the proposed approach outperforms baselines.

 **Strengths:** * The paper addresses the important problem of end-to-end learning of safe control based on the CBF-QP formulation.

* The proposed method achieves better results and computational efficiency compared to the baselines considered in the paper.

 **Weaknesses:** * The discussion of related work is extremely limited. Several works that address safety through learned certificates are omitted (see Dawson et al. 2023 for an overview), including works on learned CBFs from vision (Abdi et al. 2023, and similar):

* H. Abdi, G. Raja, and R. Ghabcheloo (2023). “Safe control using vision-based control barrier function (V-CBF)”. In: IEEE international conference on robotics and automation. IEEE, pp. 782–788.
* C. Dawson, S. Gao, and C. Fan (2023). “Safe control with learned certificates: A survey of neural lyapunov, barrier, and contraction methods for robotics and control”. In: IEEE Transactions on Robotics 39.3, pp. 1749–1767.
* While the analysis and proofs of convergence are contributions, it is not fully clear what the exact methodological novelty is. Is it the application of DYS and JFB to the CBF-QP-based safety filter formulation or something else? Maybe, this can be clarified.
* The experiment section is sparse, and the most important details belong in the main paper and not in the appendix. Baselines are neither cited nor explained properly. The presentation of the results could have been better, especially Table 1. Baselines that actually produce results need to be considered, or the failure of the baselines needs to be analyzed (e.g. the Quadcopter (100,3) only has results for the proposed method).
* Experiments with more complex systems (quadrupeds, manipulators, etc.) in collision avoidance scenarios would have been highly beneficial, but are not considered.

 **Justification of Recommendation:** In spite of the theoretical contribution, the paper lacks a proper discussion of related works, includes a sparse description of the experimental setup, and does not fully justify the choice of baselines and included experiments.

 **Specific Points of Feedback for Rebuttal:** * Please refer to the points under "Weaknesses"

Minor:

* In Table 2, the lowest GPU utilization for the Single Integrator is achieved by CVXPYLayers (121.9) but a different entry is highlighted.

**Rating:** **5: Marginally below acceptance threshold**

**Confidence:** **3: The reviewer is fairly confident that the evaluation is correct**


#### **Addressing the important computational bottleneck, but limited novelty and gaps between theory and implementation.**

**Official Review**by Program Committee 8Gh9**30 Aug 2026, 13:17 (modified: 24 Oct 2026, 08:19)**Program Chairs, Area Chairs, Senior Program Committee, Program Committee 8Gh9, Authors, Program Committee Submitted[Revisions](https://openreview.net/revisions?id=uY6RWxX9x8)

 **Paper Summary:** This paper proposes a framework for the learning of high-dimensional feedback controllers with hard safety constraints enforced by control barrier functions (CBFs). Incorporating CBFs as QP-based optimization layers can be computationally expensive, particularly in high-dimensional systems. To address this limitation, the paper combines operator splitting with Jacobian-Free Backpropagation (JFB), enabling scalable end-to-end training while retaining the safety guarantees provided by the CBF filter. The method is evaluated on high-dimensional nonlinear multi-agent control problems with state and control dimensions of up to 1,200 and 400, respectively. The experiments indicate substantial memory and runtime improvements over automatic differentiation and CVXPYLayer.

 **Strengths:** 1. The paper provides a convergence proof for policy training with embedded nonsmooth projection layers. The analysis based on Clarke generalized Jacobians is a useful theoretical contribution.

1. The method scales to high-dimensional control problems, including the experiment with 100 quadcopters and 1,200 state and 400 control dimensions.
2. The paper addresses the computational bottleneck of differentiating through CBF-QP layers. The reported results show clear reductions in time and memory usage compared with unrolled differentiation and CVXPYLayers.

 **Weaknesses:** 1. There is a gap between the theoretical guarantees and the implementation. The claimed hard safety guarantee is established for a continuous-time CBF-QP layer, while the implementation uses a finite DYS tolerance and discrete-time settings with . In addition, Theorem 12 also considers continuous-time gradient flow dynamics. The convergence claim should be stated more carefully to reflect this gap.

1. The claim of end-to-end learning is not appropriate. The paper is actually trained by directly minimizing a model-based trajectory cost through the known dynamics and the CBF layer.
2. Important experimental information is missing. The number of independent runs is not reported, and the main results do not include means and variances.
3. The baseline comparison is incomplete. Comparisons with representative learning-to-optimize (L2O) methods would strengthen the evaluation, as the main contribution focuses on learning to solve optimization problems with constraints. In addition to a CBF-based layer, the correction-based layer such as DC3, which can enforce the safety constraints with less computation time, should also be considered.
4. The novelty is limited. The method mainly combines the existing DYS and JFB techniques. The paper should clarify the new contribution beyond this integration.

 **Justification of Recommendation:** The paper addresses an important computational bottleneck and demonstrates promising scalability on high-dimensional control problems. The convergence analysis is also a useful contribution. However, the gap between the theoretical guarantees and the implementation, incomplete experimental reporting and baselines, and limited algorithmic novelty weaken the current submission. Clarifying these issues and providing more convincing comparisons would lead to a higher rating.

 **Specific Points of Feedback for Rebuttal:** 1. How do the safety and convergence guarantees apply to finite DYS tolerance and discrete-time integration?

1. How many independent runs were conducted?

**Rating:** **5: Marginally below acceptance threshold**

**Confidence:** **5: The reviewer is absolutely certain that the evaluation is correct and very familiar with the relevant literature**



#### **AI Review**

**AI Review**by AI Reviewer ()**27 Jul 2026, 07:59 (modified: 24 Oct 2026, 08:19)**Program Chairs, AI Reviewer, Area Chairs, Senior Program Committee, Authors, Program Committee Submitted[Revisions](https://openreview.net/revisions?id=lWPgdpzbf0)

 **Review:** **Title:** End-to-End Learning of Safe Optimal Feedback Control in High Dimensions with Control Barrier Function Layers

**Synopsis of the paper**
The paper studies end-to-end learning of feedback controllers with control-barrier-function safety filters embedded along simulated trajectories. It combines Davis–Yin operator splitting with Jacobian-Free Backpropagation to reduce the memory and differentiation costs of these filters. A nonsmooth convergence analysis and experiments on large multi-agent control systems are presented.

**Summary of Review**
The work addresses a concrete computational bottleneck, and the experiments demonstrate substantial memory scaling beyond the tested unrolled and CVXPYLayers implementations. Its methodological novelty lies in extending an existing DYS-JFB combination to repeated trajectory-level CBF layers and analyzing the resulting nonsmooth update. However, the hard-safety claim is not established for the finite-tolerance, discretized implementation, and the stated convergence conclusion is stronger than Theorem 12 and does not cover Algorithm 1. The theoretical differentiation argument, attribution of gains, and comparative control quality also require further substantiation.

**Strengths**

* The experiments reach a consequential scaling regime. Tables 1–2 include a system with 1,200 state and 400 control dimensions, where DYS-JFB trains within the stated GPU budget while both alternatives exceed it; this directly supports the memory-scalability argument.
* The optimization-layer construction is traceable from the original QP to implementation. Equations (7)–(14) derive the lifted feasibility sets, splitting operator, fixed point, and recovered control, while Algorithm 1 places that layer within a trajectory rollout.
* The DYS-AD comparison isolates the effect of replacing solver unrolling with JFB. Tables 1–2 show especially large GPU-memory reductions for larger quadcopter problems while retaining the same splitting-based forward formulation.
* The analysis directly targets active-set nonsmoothness rather than assuming an everywhere-differentiable safety layer. Equations (19)–(27) formulate the argument using Clarke generalized Jacobians and seek alignment with the entire Clarke subdifferential.

**Weaknesses**

* The implemented pipeline is not connected to the paper’s claimed hard-safety guarantee. Theorem 1 assumes exact continuous-time enforcement of Equation (4), whereas Algorithm 1 terminates DYS numerically, takes another fixed-point update, and advances the dynamics with explicit Euler; approximate sample-time feasibility does not imply continuous-time invariance. The claim therefore needs a sampled-data or robust-CBF result accounting for solver and integration errors, or explicit qualification accompanied by residual, margin, and inter-sample violation measurements.
* The prose overstates Theorem 12 and extends it beyond the analyzed procedure. The theorem establishes only  convergence of the stationarity measure for exact population continuous-time gradient flow, not convergence of  to a stationary point; Algorithm 1 instead uses discrete minibatch updates, numerical trajectories, and inexact fixed points. Moreover, Assumption 4’s compact parameter domain is not enforced by Equation (28) or Algorithm 1.
* The generalized differentiation identities need stronger stated justification. Equations (20)–(21) present exact generalized-Jacobian sets and equalities, although the generic Clarke chain rule provides inclusions and nonsmooth implicit differentiation requires additional regularity and compatible joint-Jacobian selections. Because Theorem 11 relies on these identities, the theorem statement should expose the conditions under which equality, rather than only an outer approximation, is valid.
* The experiments do not isolate the claimed advantage over implicit differentiation. DYS-JFB versus DYS-AD changes only the backward method, but DYS-JFB versus CVXPYLayers changes both the forward solver and differentiation method; no DYS implementation with implicit differentiation is included. Consequently, failures and resource differences relative to the implicit baseline cannot be attributed specifically to JFB rather than to solver formulation or conditioning.
* Table 1 establishes trainability but not comparative control quality. The trained objective cannot be reconstructed because running and terminal costs are reported separately without ; for the six-agent double integrator, DYS-JFB changes the regularized CVXPY result from 5.39 to 5.19 in running cost but from 0.000582 to 0.0132 in terminal cost, a factor of 22.7. Without seeds, uncertainty, or an optimal-control reference, the practical meaning of these tradeoffs and small margins is unclear.
* The reported dimensions do not characterize the actual optimization-layer scale. Assumption 3 requires full row rank for , hence , while projection onto  generally involves a state-dependent system containing ; Tables 1–2 report neither  nor sparsity, iteration counts, or factorization strategy. This prevents checking both whether the theory covers the experiments and whether the stated backward complexity reflects total layer cost.

**Suggestions for Improvement**

* Position the novelty earlier around the exact delta from the closest precursors: McKenzie et al. (2024) already combine DYS and JFB for an optimization layer, while Xiao et al. (2023) embed differentiable CBF layers in learned control. A compact comparison by forward solver, backward method, trajectory composition, and theoretical scope would clarify the contribution boundary.
* Distinguish centralized optimization-layer dimension from decentralized agent-count scalability. Qin et al. (2021) report deployment up to 1,024 agents through decentralized neural barrier certificates, so framing the present advance specifically as scaling centralized differentiable CBF-QP layers would make the dimensional claim more precise.
* Surface one representative HOCBF inequality and its initialization conditions before the experiments. The double-integrator and quadcopter results rely on HOCBFs, while the main derivation presents only the relative-degree-one construction; a concise formula would connect the method to those benchmarks.
* Reorganize the convergence section so that the adjoint, Hamiltonian gradient, and trajectory-level quantity  are defined before Equation (21), followed by an intuitive dependency map from assumptions to contraction, descent, and convergence. This would make the theoretical scope easier to evaluate in a linear reading.

**Additional Details and Minor Issues**

* Equation (1) imposes , but Equations (5)–(6) omit  unless actuator limits are included in the stacked inequalities.
* The transition from scalar  in Equations (2)–(4) to  inequalities in Equation (7) should be defined explicitly.
* Table 2 contradicts the claim of lower CPU and GPU memory “across all examples”: CVXPYLayers uses 121.9 MB GPU memory versus 564.5 MB for DYS-JFB on the single-integrator task.
* The paragraph after Assumption 4 refers to “Theorem 19,” which appears to mean Corollary 9.
* Algorithm 1, line 12 should specify which fixed-point iterate is detached by the stop-gradient operation.

**References**

McKenzie, D., Heaton, H., & Fung, S. W. (2024). Differentiating through integer linear programs with quadratic regularization and Davis–Yin splitting.  *Transactions on Machine Learning Research* .

Qin, Z., Zhang, K., Chen, Y., Chen, J., & Fan, C. (2021). Learning safe multi-agent control with decentralized neural barrier certificates.  *International Conference on Learning Representations* .

Xiao, W., Wang, T.-H., Hasani, R., Chahine, M., Amini, A., Li, X., & Rus, D. (2023). BarrierNet: Differentiable control barrier functions for learning of safe robot control.  *IEEE Transactions on Robotics, 39* (3), 2289–2307.

# Answers


**Reviewer ELP6 (6)

On novelty: We respectfully disagree with “incremental”. Both our problem and theory extend substantially from existing work. Please see response to 4KsJ

On policy quality: Tab 1 reports running and terminal costs averaged over initial states, quantifying trajectory performance, as is standard in high-dim problems. We have highlighted this in draft

On comparison: We trained the same network without projection on the 6 DI experiment, adding a Gaussian obstacle penalty of weight w to the cost, we evaluated it raw and with a CBF-QP applied at deployment. All methods were tested on 64 shared initial states. With low w, the raw policy collides in 98.44% of runs; adding the QP removes collisions but increases terminal cost G to 0.580, compared with 0.0146 for ours, failing to reach targets, since the policy never saw the projections in training and is pushed outside the regime it learned. With higher w, the policy avoids collisions but becomes conservative, with running cost L=8.661 versus 5.206 for ours. Ours has no collisions with lowest running and terminal costs. Penalties can work, but only with careful tuning, whereas our method gives safety and near optimal solution directly, as in Xiao 2023. Results added to draft

On Asms: Asm. 7 requires bounded variance which is standard in SGD proofs ( Buttou 2018), also its the average of the h term, which should be nonzero. Asm 8 is time regularity, also standard but can be stronger, we numerically verify this in Fig 4

Reviewer EuaX (6)

On Asm 3:These are sufficient conditions for convergence. Both DI examples violate the rank condition yet train well in testing; SI and quadcopter can satisfy it. Full row rank ensures uniform contraction of the lifted DYS operator. Weaker conditions on active constraints or the subspace affecting control output can suffice for JFB descent/convergence despite noncontracting auxiliary directions. We have clarified that the theory is sufficient and not necessary

On CBF errors for relaxed baseline: We use high slack penalty for relaxed CVXPY models, we observe no CBF violation in final checkpts

On coupled constraints: Great point! We added three DI agents with pairwise collision-avoidance CBFs, making the QP inseparable across agents. Over 256 test starts, the best safe DYS-JFB checkpoint has minimum observed separation 0.71 (required: 0.70). At dt=0.02, costs are (4.79, 0.27) for DYS-JFB vs. (4.36, 0.25) for CVXPYLayers, with ~20× lower runtime per epoch. We have included these results and will add a larger coupled example to test scalability beyond CVXPYLayers’ feasible range

On time at matched cost: Our focus is training beyond baselines’ computational limits. We already show CVXPY achieves lower costs and can be preferable on smaller problems when IFT is affordable. DYS-JFB uses approximate gradients to reduce compute and memory, enabling the 30 and 100 quadcopter experiment. At this scale, matched-cost timing is unavailable as no baseline can be trained

Reviewer 4Ksj (5)

On related work: Thank you! We have added them to the manuscript.

On novelty: Thank you for recognizing the convergence analysis. Our contribution is making end-to-end policy training scalable when state-dependent CBF-QPs must be solved and differentiated through at every time step of every training trajectory. We designed the splitting to limit nonsmoothness reaching the primal variable, which enables our analysis including 1) descent for all Clarke Jacobians of the trajectory objective with a nonsmooth layer at every time step (McKenzie et al. a single layer and for a single Clarke Jacobian; Gelphman et al. assume contraction without proof), and 2) stationarity for gradient flow. To our knowledge this is the first such guarantee in control. DYS-JFB also has the lowest per-epoch memory and  time in all examples and is the only method that trains the 100-quadcopter problem.

On experimental details:We have added and addressed baseline and table details in the main text. In the 100 quadcopter example, both tested baselines exceed GPU memory limit, while DYS-JFB completes training. This demonstrates the scalability advantage motivating our work

On more complex experiments: Thanks for pointing us to these experiments! We intend to extend our work along these lines in the future, additional results are also added, see responses to EuaX and ELP6

Reviewer 8Gh9 (5)

On disc. vs. cont. time: We have clarified the scope of cont. time theory relative to disc. implementation. Gaps exist under discretization but is common in CBF theory and QP solvers. Lower tolerance and dt help, we observe no safety violation in our testing

On seeded runs: see tab 4 and pg 22 in appendix, we added details

On end-to-end learning: we train policy parameters over traj. cost through both the dynamics and CBF layer. This is end-to-end model-based learning; known dynamics do not preclude it

On L2O and DC3: L2O learns solvers, not safe control policies and is not fitting baseline. We test DC3's correction (using its repo defaults, only LR tuned) as the safety layer in a 3-coupled agent test. The best result worsened sol. quality by 50% in L and G and only 7% of paths were safe . DYS-JFB, trained identically, was safe 100%. DC3 only gives approximate feasibility with no hard guarantee. We have included this in the draft

On novelty: We respectfully disagree. Embedding DYS-JFB in optimal control with CBFs is nontrivial since each state-dependent QP affects subsequent states and safety layers. Prior DYS-JFB theory for a single layer does not apply. Active-set changes further make this composition nonsmooth. We address both the repeated computational bottleneck and this theoretical challenge by descent uniformly over Clarke subgradients and stationarity for idealized gradient flow under the stated assumptions. We haven’t seen these problems be solved for dim > 10

AI Reviewer

We appreciate your comments, majority of these questions have answers in the appendix, we have further clarified and improved our writing

On Clarke Jacobian selection in proof: We prove against all Clarke Jacobians, hence no selection is needed and this makes our results strong and novel

On separate JFB’s and DYS's benefit: We cover these exact points under final discussion on page 22 and 23 of the appendix

On implementation details and hyperparameters:These are reported in the appendix from page 18 onwards, we have incorporated them to the main text as best as we can

On Asm 3 rank condition and claims: Please see response to EuaX

On writing, proof notation, theory scope and related work: We believe we extensively differentiated from existing work in method design, literature review and appendix. We have changed writing to address all mentioned points

On disc. vs. cont. time: Our theory is cont. time. Gap exist under discretization as is standard in CBF theory, we inherit the guarantee in cont. time. Note we do not observe safety violations in any numerical testing. Thm 12 establishes convergence in gradient flow. Due to nonsmooth CBF layer at every time step rendering most analysis tools infeasible, we have to circumvent them with new techniques from nonsmooth analysis, GD convergence is to our knowledge, simply impossible. Similarly, no divergent runs in training. Adjusting solver tolerance or st can help if violations occur. We clarified these point in draft

AC message:

We thank the reviewers and the AC for their time and constructive feedback.

* We want to flag two points in 8Gh9’s review that we believe merit clarification. First, model-based training is compatible with end-to-end learning: our policy is trained from trajectory costs through the dynamics and CBF-QP layers, as other reviewers recognize. Second, DC3’s authors describe their method as “overkill for solving convex quadratic programs” and recommend specialized alternatives (Donti et al., 2021, §4.1), supporting CVXPYLayers as a direct baseline for the same CBF-QP. We also tested DC3 in response to the review and found no gains, as detailed in our rebuttal. We omitted this quote there due to the character limit.
* We believe the reviews understate our contributions. 1. Our theory derives novel, critical results using new techniques, not merely combining existing work. Numerically, we tackle problems beyond existing methods’ limit (see 4Ksj). 2. We added 2 new experiments comparing against soft penalties with test-time filters and testing agent coupling, both supporting our claims (see ELP5, EuaX). More are also planned. 3. Remaining concerns largely relate to clarity, with many answers already in the appendix. We have revised the text to clarify contributions and scope, moving implementation details to the main text where space permits.

We believe all points are well addressed with no outstanding concerns, we thank you again for your time.

**
