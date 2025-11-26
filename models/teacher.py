"""
Teacher Model - Ensemble Knowledge Distillation
Teacher learns from weighted ensemble of student predictions (architecturally agnostic).
No weight copying - pure knowledge distillation approach.

CRITICAL FIXES:
1. Proper parameter registration for optimizer compatibility
2. Logits output (no sigmoid) for proper knowledge distillation
3. Gradient clipping and stabilization support
4. Temperature scaling support
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy


class TeacherModel(nn.Module):
    """
    Teacher model using Ensemble Knowledge Distillation.
    
    The teacher learns from a weighted ensemble of student predictions, where weights
    are determined by the judge's quality scores. This approach is architecturally
    agnostic - the teacher can learn from any student's output regardless of architecture.
    
    CRITICAL: Teacher outputs LOGITS (not sigmoid) for proper knowledge distillation.
    Students output sigmoid, but teacher must output logits to avoid gradient saturation.
    """
    
    def __init__(self, student_model, use_logits=True, max_grad_norm=None):
        """
        Args:
            student_model: The student model (usually Student A/UNet) to initialize the teacher.
            use_logits: If True, teacher outputs logits (recommended for KD). If False, outputs sigmoid.
            max_grad_norm: Maximum gradient norm for clipping (None = no clipping).
        """
        super(TeacherModel, self).__init__()
        
        # CRITICAL FIX: Properly register the model as a submodule
        # This ensures teacher.parameters() works correctly with optimizers
        self.model = copy.deepcopy(student_model)
        
        # Store configuration
        self.use_logits = use_logits
        self.max_grad_norm = max_grad_norm
        
        # Freeze/unfreeze state
        self._frozen = False
    
    def forward(self, x):
        """
        Forward pass through teacher.
        
        CRITICAL: Returns LOGITS (not sigmoid) for proper knowledge distillation.
        This prevents gradient saturation and allows soft targets to work correctly.
        """
        # Get output from the underlying model
        # CRITICAL FIX: Student models (UNet, Geom-Aware, Swin-UNet) now ALL output logits
        # So we don't need to convert from sigmoid to logits - just return the logits directly
        output = self.model(x)
        
        # CRITICAL FIX: Since underlying model already outputs logits, just return them
        # The old code was converting sigmoid → logits, but that's no longer needed
        if self.use_logits:
            # Underlying model already outputs logits, so return directly
            return output
        else:
            # If use_logits=False, apply sigmoid to convert logits to probabilities
            # (Not recommended for KD, but kept for backward compatibility)
            return torch.sigmoid(output)
    
    def clip_gradients(self):
        """
        Clip gradients if max_grad_norm is set.
        Call this after loss.backward() but before optimizer.step().
        """
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
    
    def freeze(self):
        """Freeze teacher parameters (useful for warm-up stages)"""
        for param in self.model.parameters():
            param.requires_grad = False
        self._frozen = True
    
    def unfreeze(self):
        """Unfreeze teacher parameters"""
        for param in self.model.parameters():
            param.requires_grad = True
        self._frozen = False
    
    def get_state_dict(self):
        """Get teacher state dict"""
        return self.model.state_dict()
    
    def load_state_dict(self, state_dict):
        """Load teacher state dict"""
        self.model.load_state_dict(state_dict)
    
    def parameters(self):
        """
        CRITICAL FIX: Ensure parameters() returns model parameters correctly.
        This is necessary for optimizer compatibility.
        """
        return self.model.parameters()
    
    def named_parameters(self):
        """Return named parameters for optimizer compatibility"""
        return self.model.named_parameters()
    
    def train(self, mode=True):
        """Set training mode"""
        super().train(mode)
        self.model.train(mode)
        return self
    
    def eval(self):
        """Set evaluation mode"""
        super().eval()
        self.model.eval()
        return self
