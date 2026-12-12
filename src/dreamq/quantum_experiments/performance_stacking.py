"""Small calibrated stacks of caller-owned, training-only OOF margins.

No ranks or empirical CDFs are used: inference remains a continuous function of
each expert's margin, including values outside its training range.  The caller
must produce the OOF matrix inside the current training partition; this class
does not create folds or establish that provenance itself.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class OOFStacker:
    """Nonnegative calibrated experts combined by a regularized simplex head.

    Each column receives a robust affine scale and a regularized sigmoid
    calibration with nonnegative slope.  The stack combines the *logits*, so
    calibration does not saturate or introduce score ties.  Its weights sum to
    one and are shrunk toward a prior with half the mass on the teacher.
    """

    def __init__(self, teacher_index=0, shrinkage=.02):
        self.teacher_index = teacher_index
        self.shrinkage = shrinkage

    @staticmethod
    def _matrix(matrix):
        values = np.asarray(matrix, dtype=float)
        if values.ndim != 2 or not all(values.shape) or not np.isfinite(values).all():
            raise ValueError('Stacking margins must be a nonempty finite matrix')
        return values

    @staticmethod
    def _loss(logits, y):
        # Equivalent to softplus(logits) - y*logits, with less cancellation for
        # correctly classified, large positive logits.
        return np.logaddexp(0., np.where(y == 1, -logits, logits)).mean()

    @staticmethod
    def _offset(logits, y):
        """Fit only an intercept for a fixed logit blend."""
        def objective(value):
            scores = logits + value[0]
            return (OOFStacker._loss(scores, y) + 5e-7*value[0]**2,
                    np.array([(expit(scores)-y).mean()+1e-6*value[0]]))
        result = minimize(objective, np.zeros(1), jac=True, method='L-BFGS-B',
                          bounds=[(-20., 20.)], options={'maxiter':100, 'ftol':1e-12})
        return float(result.x[0]) if result.success and np.isfinite(result.x).all() else 0.

    def fit(self, matrix, y):
        values = self._matrix(matrix)
        target = np.asarray(y, dtype=float)
        if target.shape != (len(values),) or not np.isin(target, [0., 1.]).all() or len(np.unique(target)) != 2:
            raise ValueError('Stacking targets must align with margins and contain both binary classes')
        if not isinstance(self.teacher_index, (int, np.integer)) or not 0 <= self.teacher_index < values.shape[1]:
            raise ValueError('Teacher index is outside the expert columns')
        if not np.isfinite(self.shrinkage) or self.shrinkage < 0:
            raise ValueError('Stacking shrinkage must be finite and nonnegative')

        self.n_features_in_ = values.shape[1]
        self.center_ = np.median(values, axis=0)
        deviations = values-self.center_
        robust = 1.4826*np.median(np.abs(deviations), axis=0)
        ordinary = np.std(values, axis=0)
        self.scale_ = np.where(robust > 1e-10, robust,
                               np.where(ordinary > 1e-10, ordinary, 1.))
        scaled = deviations/self.scale_
        if not np.isfinite(scaled).all():
            raise ValueError('Stacking affine scaling produced nonfinite values')
        prevalence = float(target.mean())
        initial_intercept = float(np.log(prevalence/(1.-prevalence)))
        self.calibration_slopes_ = np.zeros(self.n_features_in_)
        self.calibration_intercepts_ = np.full(self.n_features_in_, initial_intercept)
        calibrations = []
        for column in range(self.n_features_in_):
            feature = scaled[:, column]
            constant = bool(np.ptp(feature) <= 1e-12)
            if constant:
                calibrations.append({'column':column, 'constant':True, 'success':True,
                                     'fallback':False, 'message':'constant expert: prevalence intercept'})
                continue

            def objective(parameters):
                slope, intercept = parameters
                scores = slope*feature+intercept
                residual = expit(scores)-target
                return (self._loss(scores, target) + .005*slope*slope,
                        np.array([np.mean(residual*feature)+.01*slope, residual.mean()]))

            result = minimize(objective, np.array([.1, initial_intercept]), jac=True,
                              method='L-BFGS-B', bounds=[(0., 20.), (-20., 20.)],
                              options={'maxiter':200, 'ftol':1e-12, 'gtol':1e-8})
            success = bool(result.success and np.isfinite(result.x).all())
            if success:
                self.calibration_slopes_[column] = result.x[0]
                self.calibration_intercepts_[column] = result.x[1]
            calibrations.append({'column':column, 'constant':False, 'success':success,
                                 'fallback':not success, 'message':str(result.message)})

        calibrated = scaled*self.calibration_slopes_+self.calibration_intercepts_
        if self.n_features_in_ == 1:
            self.prior_ = np.ones(1)
        else:
            self.prior_ = np.full(self.n_features_in_, .5/(self.n_features_in_-1))
            self.prior_[self.teacher_index] = .5
        self.equal_weights_ = np.full(self.n_features_in_, 1./self.n_features_in_)
        self.equal_intercept_ = self._offset(calibrated@self.equal_weights_, target)
        self.teacher_blend_intercept_ = self._offset(calibrated@self.prior_, target)

        def objective(parameters):
            weights, intercept = parameters[:-1], parameters[-1]
            scores = calibrated@weights+intercept
            residual = expit(scores)-target
            difference = weights-self.prior_
            loss = (self._loss(scores, target)+.5*self.shrinkage*np.dot(difference, difference)
                    +5e-7*intercept*intercept)
            gradient = np.r_[calibrated.T@residual/len(target)+self.shrinkage*difference,
                             residual.mean()+1e-6*intercept]
            return loss, gradient

        initial = np.r_[self.prior_, self.teacher_blend_intercept_]
        result = minimize(objective, initial, jac=True, method='SLSQP',
                          bounds=[(0., 1.)]*self.n_features_in_+[(-20., 20.)],
                          constraints=[{'type':'eq', 'fun':lambda p:float(p[:-1].sum()-1.),
                                        'jac':lambda p:np.r_[np.ones(self.n_features_in_), 0.]}],
                          options={'maxiter':250, 'ftol':1e-11})
        success = bool(result.success and np.isfinite(result.x).all()
                       and abs(result.x[:-1].sum()-1.) <= 1e-6
                       and np.min(result.x[:-1]) >= -1e-8
                       and objective(result.x)[0] <= objective(initial)[0]+1e-9)
        if success:
            self.weights_ = np.maximum(result.x[:-1], 0.)
            self.weights_ /= self.weights_.sum()
            self.intercept_ = float(result.x[-1])
        else:
            self.weights_ = self.prior_.copy()
            self.intercept_ = self.teacher_blend_intercept_
        self.audit = {
            'rows':len(values), 'columns':self.n_features_in_, 'teacher_index':int(self.teacher_index),
            'normalization':'training median and MAD; standard deviation fallback; continuous affine',
            'score_space':'calibrated logits, no empirical CDF or probability clipping',
            'center':self.center_.tolist(), 'scale':self.scale_.tolist(),
            'calibration_slopes':self.calibration_slopes_.tolist(),
            'calibration_intercepts':self.calibration_intercepts_.tolist(),
            'calibrations':calibrations, 'calibration_slope_bounds':[0., 20.],
            'prior':self.prior_.tolist(), 'weights':self.weights_.tolist(),
            'intercept':self.intercept_, 'equal_intercept':self.equal_intercept_,
            'teacher_blend_intercept':self.teacher_blend_intercept_,
            'shrinkage':float(self.shrinkage), 'optimizer':'SLSQP',
            'success':success, 'fallback_to_prior':not success, 'message':str(result.message),
            'objective_initial':float(objective(initial)[0]),
            'objective_final':float(objective(np.r_[self.weights_, self.intercept_])[0]),
            'provenance':'caller must supply OOF margins restricted to its current training partition',
        }
        return self

    def _calibrated(self, matrix):
        if not hasattr(self, 'weights_'):
            raise ValueError('Fit the OOF stacker before inference')
        values = self._matrix(matrix)
        if values.shape[1] != self.n_features_in_:
            raise ValueError('Inference expert columns differ from the fitted stack')
        calibrated = ((values-self.center_)/self.scale_)*self.calibration_slopes_+self.calibration_intercepts_
        if not np.isfinite(calibrated).all():
            raise ValueError('Stacking calibration produced nonfinite logits')
        return calibrated

    def score(self, matrix):
        return self._calibrated(matrix)@self.weights_+self.intercept_

    def equal_score(self, matrix):
        return self._calibrated(matrix)@self.equal_weights_+self.equal_intercept_

    def teacher_blend_score(self, matrix):
        return self._calibrated(matrix)@self.prior_+self.teacher_blend_intercept_
